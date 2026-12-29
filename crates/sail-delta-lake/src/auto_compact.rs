// SPDX-License-Identifier: Apache-2.0

//! Delta Lake auto compaction. After a statement whose commits add the files that it wrote,
//! OPTIMIZE compacts the small files of the table partitions that those commits added files to.
//!
//! The process counts the files of each table partition that its commits add and remove, and
//! keeps whether auto compaction has compacted the partition since its count started. A
//! partition that auto compaction has not compacted is compacted after the next write to it;
//! after that, once its count reaches `minNumFiles`. The counts belong to the server process
//! and start empty.
//!
//! The compaction runs on the path of the table, after a statement of a session with a job
//! list. Commits of streaming queries leave no compaction. A catalog-managed table is not
//! compacted: the commit that creates one from a query logs a warning, and its later commits,
//! which the catalog stages, do not reach auto compaction.

use std::collections::{HashMap, HashSet};
use std::fmt;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use datafusion::arrow::datatypes::SchemaRef;
use datafusion::physical_plan::ExecutionPlan;
use datafusion::prelude::{SessionConfig, SessionContext};
use datafusion_common::{Column, DataFusionError, Result, plan_datafusion_err};
use datafusion_expr::{BinaryExpr, Expr, Extension, LogicalPlan, Operator};
use indexmap::{IndexMap, IndexSet};
use log::warn;
use rand::seq::SliceRandom;
use sail_catalog::manager::CatalogManager;
use sail_common_datafusion::datasource::{OptionLayer, SourceInfo};
use sail_common_datafusion::extension::{SessionExtension, SessionExtensionAccessor};
use sail_common_datafusion::lakeprocedure::{LakeProcedurePredicate, LakeProcedureRootPlacement};
use sail_common_datafusion::session::config::SessionConfigService;
use sail_common_datafusion::session::job::{PostCommitJob, PostCommitJobs};
use sail_physical_plan::lake_procedure::LakeProcedureExec;
use url::Url;

use crate::procedure::{DeltaMaintenanceNode, auto_compaction_call};
use crate::spec::{Add, ColumnMappingMode, CommitAction, Remove};
use crate::table::DeltaSnapshot;

const ENABLED: &str = "spark.databricks.delta.autoCompact.enabled";
const MAX_FILE_SIZE: &str = "spark.databricks.delta.autoCompact.maxFileSize";
const MIN_FILE_SIZE: &str = "spark.databricks.delta.autoCompact.minFileSize";
const MIN_NUM_FILES: &str = "spark.databricks.delta.autoCompact.minNumFiles";
const MAX_NUM_MODIFIED_PARTITIONS: &str =
    "spark.databricks.delta.autoCompact.maxNumModifiedPartitions";
const MAX_TABLE_PARTITION_STATS: &str = "spark.databricks.delta.autoCompact.maxTablePartitionStats";
const PARTITION_STATS_SIZE: &str = "spark.databricks.delta.autoCompact.partitionStatsSize";
const EARLY_SKIP: &str = "spark.databricks.delta.autoCompact.earlySkipPartitionTable.enabled";
const MODIFIED_PARTITIONS_ONLY: &str =
    "spark.databricks.delta.autoCompact.modifiedPartitionsOnly.enabled";
const NON_BLIND_APPEND: &str = "spark.databricks.delta.autoCompact.nonBlindAppend.enabled";
const RESERVE_PARTITIONS: &str = "spark.databricks.delta.autoCompact.reservePartitions.enabled";
const RECORD_PARTITION_STATS: &str =
    "spark.databricks.delta.autoCompact.recordPartitionStats.enabled";
const THROW_ON_ERROR: &str = "spark.databricks.delta.postCommitHook.throwOnError";
const OPTIMIZE_MIN_FILE_SIZE: &str = "spark.databricks.delta.optimize.minFileSize";
const OPTIMIZE_MAX_FILE_SIZE: &str = "spark.databricks.delta.optimize.maxFileSize";
const OPTIMIZE_MAX_DELETED_ROWS_RATIO: &str = "spark.databricks.delta.optimize.maxDeletedRowsRatio";

const AUTO_COMPACT_PROPERTY: &str = "delta.autoOptimize.autoCompact";
const AUTO_OPTIMIZE_PROPERTY: &str = "delta.autoOptimize";

/// The values of the partition columns of a file, by physical column name, sorted by name.
type PartitionKey = Vec<(String, Option<String>)>;

/// The auto compaction settings of a session.
#[derive(Debug, Clone, PartialEq)]
struct Settings {
    /// Whether the session enables or disables auto compaction for every table.
    enabled: Option<bool>,
    max_file_size: u64,
    min_file_size: Option<u64>,
    min_num_files: u64,
    max_num_modified_partitions: usize,
    max_table_partition_stats: usize,
    partition_stats_size: usize,
    early_skip: bool,
    modified_partitions_only: bool,
    non_blind_append: bool,
    reserve_partitions: bool,
    record_partition_stats: bool,
    throw_on_error: bool,
    max_deleted_rows_ratio: Option<String>,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            enabled: None,
            max_file_size: 128 << 20,
            min_file_size: None,
            min_num_files: 50,
            max_num_modified_partitions: 128,
            max_table_partition_stats: 16384,
            partition_stats_size: 65536,
            early_skip: true,
            modified_partitions_only: true,
            non_blind_append: false,
            reserve_partitions: true,
            record_partition_stats: true,
            throw_on_error: false,
            max_deleted_rows_ratio: None,
        }
    }
}

impl Settings {
    fn from_session(config: &SessionConfig) -> Result<Self> {
        let Some(service) = config.get_extension::<SessionConfigService>() else {
            return Ok(Self::default());
        };
        let get = |key: &str| service.get_option(key);
        let bool_or = |key: &str, default: bool| -> Result<bool> {
            get(key)?
                .map(|value| parse_bool(key, &value))
                .transpose()
                .map(|value| value.unwrap_or(default))
        };
        let size = |key: &str| -> Result<Option<u64>> {
            get(key)?
                .map(|value| {
                    value.trim().parse::<u64>().map_err(|_| {
                        plan_datafusion_err!("{key} must be a non-negative integer, got: {value}")
                    })
                })
                .transpose()
        };
        let positive = |key: &str, default: usize| -> Result<usize> {
            match size(key)? {
                None => Ok(default),
                Some(0) => Err(plan_datafusion_err!("{key} must be positive")),
                Some(value) => usize::try_from(value)
                    .map_err(|_| plan_datafusion_err!("{key} is too large: {value}")),
            }
        };
        let defaults = Self::default();
        Ok(Self {
            enabled: get(ENABLED)?
                .map(|value| parse_bool(ENABLED, &value))
                .transpose()?,
            max_file_size: match size(MAX_FILE_SIZE)? {
                Some(0) => return Err(plan_datafusion_err!("{MAX_FILE_SIZE} must be positive")),
                value => value.unwrap_or(defaults.max_file_size),
            },
            min_file_size: size(MIN_FILE_SIZE)?,
            min_num_files: size(MIN_NUM_FILES)?.unwrap_or(defaults.min_num_files),
            max_num_modified_partitions: positive(
                MAX_NUM_MODIFIED_PARTITIONS,
                defaults.max_num_modified_partitions,
            )?,
            max_table_partition_stats: positive(
                MAX_TABLE_PARTITION_STATS,
                defaults.max_table_partition_stats,
            )?,
            partition_stats_size: positive(PARTITION_STATS_SIZE, defaults.partition_stats_size)?,
            early_skip: bool_or(EARLY_SKIP, defaults.early_skip)?,
            modified_partitions_only: bool_or(
                MODIFIED_PARTITIONS_ONLY,
                defaults.modified_partitions_only,
            )?,
            non_blind_append: bool_or(NON_BLIND_APPEND, defaults.non_blind_append)?,
            reserve_partitions: bool_or(RESERVE_PARTITIONS, defaults.reserve_partitions)?,
            record_partition_stats: bool_or(
                RECORD_PARTITION_STATS,
                defaults.record_partition_stats,
            )?,
            throw_on_error: bool_or(THROW_ON_ERROR, defaults.throw_on_error)?,
            max_deleted_rows_ratio: get(OPTIMIZE_MAX_DELETED_ROWS_RATIO)?,
        })
    }

    /// Whether a failed compaction fails its statement, when the other settings are invalid. A
    /// value that is not a boolean counts as false.
    fn throw_on_error_from_session(config: &SessionConfig) -> bool {
        config
            .get_extension::<SessionConfigService>()
            .and_then(|service| service.get_option(THROW_ON_ERROR).ok().flatten())
            .is_some_and(|value| value.trim().eq_ignore_ascii_case("true"))
    }

    /// The options of the OPTIMIZE that compacts files: files smaller than the minimum size are
    /// compacted into files of up to the maximum size.
    fn optimize_options(&self) -> Vec<(String, String)> {
        let min_file_size = self.min_file_size.unwrap_or(self.max_file_size / 2);
        let mut options = vec![
            (
                OPTIMIZE_MIN_FILE_SIZE.to_string(),
                min_file_size.to_string(),
            ),
            (
                OPTIMIZE_MAX_FILE_SIZE.to_string(),
                self.max_file_size.to_string(),
            ),
        ];
        if let Some(ratio) = &self.max_deleted_rows_ratio {
            options.push((OPTIMIZE_MAX_DELETED_ROWS_RATIO.to_string(), ratio.clone()));
        }
        options
    }
}

fn parse_bool(key: &str, value: &str) -> Result<bool> {
    match value.trim().to_ascii_lowercase().as_str() {
        "true" => Ok(true),
        "false" => Ok(false),
        _ => Err(plan_datafusion_err!(
            "{key} must be true or false, got: {value}"
        )),
    }
}

/// Whether the table properties enable auto compaction. A property enables it only with the
/// value `true`, in any case.
fn table_enabled(configuration: &HashMap<String, String>) -> bool {
    [AUTO_OPTIMIZE_PROPERTY, AUTO_COMPACT_PROPERTY]
        .iter()
        .any(|key| {
            configuration
                .get(*key)
                .is_some_and(|value| value.trim().eq_ignore_ascii_case("true"))
        })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PartitionStat {
    num_files: i64,
    compacted: bool,
}

/// The file counts of the table partitions that the commits of this process touched, and the
/// partitions that an auto compaction is running for. Tables and the partitions of each table
/// are kept from the least to the most recently counted.
#[derive(Debug)]
struct State {
    max_table_partitions: usize,
    max_partitions: usize,
    num_partitions: usize,
    tables: IndexMap<String, IndexMap<PartitionKey, PartitionStat>>,
    reserved: HashMap<String, HashSet<PartitionKey>>,
}

impl State {
    fn new(max_table_partitions: usize, max_partitions: usize) -> Self {
        Self {
            max_table_partitions,
            max_partitions,
            num_partitions: 0,
            tables: IndexMap::new(),
            reserved: HashMap::new(),
        }
    }

    /// Adds the net file count changes of one commit to the counts of a table. A partition
    /// whose count is no longer positive is forgotten, and the least recently counted partitions
    /// and tables are forgotten when there are more than the limits allow.
    fn merge(&mut self, table_id: &str, changes: IndexMap<PartitionKey, i64>) {
        if changes.is_empty() {
            return;
        }
        let mut partitions = self.tables.shift_remove(table_id).unwrap_or_default();
        self.num_partitions -= partitions.len();
        // The changed partitions move to the end, in the order of the changes.
        let changed = changes
            .iter()
            .filter_map(|(key, change)| {
                let stat = match partitions.get(key) {
                    Some(stat) => PartitionStat {
                        num_files: stat.num_files + change,
                        compacted: stat.compacted,
                    },
                    None => PartitionStat {
                        num_files: *change,
                        compacted: false,
                    },
                };
                (stat.num_files > 0).then(|| (key.clone(), stat))
            })
            .collect::<Vec<_>>();
        partitions.retain(|key, _| !changes.contains_key(key));
        partitions.extend(changed);
        self.insert_table(table_id, partitions);
        while self.num_partitions > self.max_partitions {
            let Some((_, partitions)) = self.tables.shift_remove_index(0) else {
                break;
            };
            self.num_partitions -= partitions.len();
        }
    }

    fn insert_table(
        &mut self,
        table_id: &str,
        mut partitions: IndexMap<PartitionKey, PartitionStat>,
    ) {
        if partitions.is_empty() {
            return;
        }
        if partitions.len() > self.max_table_partitions {
            let excess = partitions.len() - self.max_table_partitions;
            partitions.drain(..excess);
        }
        self.num_partitions += partitions.len();
        self.tables.insert(table_id.to_string(), partitions);
    }

    fn max_num_files(&self, table_id: &str) -> i64 {
        self.tables
            .get(table_id)
            .and_then(|partitions| partitions.values().map(|stat| stat.num_files).max())
            .unwrap_or(0)
    }

    /// The partitions that auto compaction has not compacted, or that have at least
    /// `min_num_files` files. A partition without a count does not qualify.
    fn partitions_to_compact(
        &self,
        table_id: &str,
        partitions: Vec<PartitionKey>,
        min_num_files: u64,
    ) -> Vec<PartitionKey> {
        let Some(stats) = self.tables.get(table_id) else {
            return vec![];
        };
        partitions
            .into_iter()
            .filter(|key| {
                stats.get(key).is_some_and(|stat| {
                    !stat.compacted || u64::try_from(stat.num_files).unwrap_or(0) >= min_num_files
                })
            })
            .collect()
    }

    fn mark_compacted(&mut self, table_id: &str, partitions: &[PartitionKey]) {
        if let Some(stats) = self.tables.get_mut(table_id) {
            for key in partitions {
                if let Some(stat) = stats.get_mut(key) {
                    stat.compacted = true;
                }
            }
        }
    }

    fn unreserved(&self, table_id: &str, partitions: Vec<PartitionKey>) -> Vec<PartitionKey> {
        match self.reserved.get(table_id) {
            Some(reserved) => partitions
                .into_iter()
                .filter(|key| !reserved.contains(key))
                .collect(),
            None => partitions,
        }
    }

    fn reserve(&mut self, table_id: &str, partitions: &[PartitionKey]) {
        if !partitions.is_empty() {
            self.reserved
                .entry(table_id.to_string())
                .or_default()
                .extend(partitions.iter().cloned());
        }
    }

    fn release(&mut self, table_id: &str, partitions: &[PartitionKey]) {
        if let Some(reserved) = self.reserved.get_mut(table_id) {
            for key in partitions {
                reserved.remove(key);
            }
            if reserved.is_empty() {
                self.reserved.remove(table_id);
            }
        }
    }

    /// Chooses what to compact after a commit that added files to `partitions`, and reserves
    /// the partitions that it chooses. Returns nothing when there is nothing to compact; an
    /// empty choice compacts the whole table.
    fn choose(
        &mut self,
        table_id: &str,
        partitions: Vec<PartitionKey>,
        settings: &Settings,
    ) -> Option<Vec<PartitionKey>> {
        let modified_only = settings.modified_partitions_only;
        let reserve = modified_only && settings.reserve_partitions;
        let free = if reserve {
            self.unreserved(table_id, partitions)
        } else {
            partitions
        };
        if free.is_empty() {
            return None;
        }
        let mut chosen = if modified_only {
            let min_num_files = if settings.early_skip {
                settings.min_num_files
            } else {
                0
            };
            let chosen = self.partitions_to_compact(table_id, free, min_num_files);
            if chosen.is_empty() {
                return None;
            }
            chosen
        } else {
            if settings.early_skip
                && u64::try_from(self.max_num_files(table_id)).unwrap_or(0) < settings.min_num_files
            {
                return None;
            }
            vec![]
        };
        if modified_only && chosen.len() > settings.max_num_modified_partitions {
            chosen.shuffle(&mut rand::rng());
            chosen.truncate(settings.max_num_modified_partitions);
        }
        if reserve {
            self.reserve(table_id, &chosen);
        }
        Some(chosen)
    }
}

/// The partition file counts and reservations of auto compaction, shared by the sessions of a
/// server. The counts start empty when the server starts, and their limits are the settings of
/// the first session that counts files.
#[derive(Default)]
pub struct DeltaAutoCompaction {
    state: Mutex<Option<State>>,
}

impl fmt::Debug for DeltaAutoCompaction {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DeltaAutoCompaction")
            .finish_non_exhaustive()
    }
}

impl SessionExtension for DeltaAutoCompaction {
    fn name() -> &'static str {
        "DeltaAutoCompaction"
    }
}

impl DeltaAutoCompaction {
    fn lock(&self) -> MutexGuard<'_, Option<State>> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn with_state<T>(&self, settings: &Settings, f: impl FnOnce(&mut State) -> T) -> T {
        let mut state = self.lock();
        f(state.get_or_insert_with(|| {
            State::new(
                settings.max_table_partition_stats,
                settings.partition_stats_size,
            )
        }))
    }

    fn release(&self, table_id: &str, partitions: &[PartitionKey]) {
        if let Some(state) = self.lock().as_mut() {
            state.release(table_id, partitions);
        }
    }
}

/// What auto compaction takes from the session of a commit.
#[derive(Clone)]
pub(crate) struct AutoCompaction {
    state: Arc<DeltaAutoCompaction>,
    jobs: Option<Arc<PostCommitJobs>>,
    /// The settings, or why they are invalid. Invalid settings leave the commit in place and
    /// uncounted: after a write, the statement reports them the way it reports a failed
    /// compaction.
    settings: std::result::Result<Arc<Settings>, InvalidSettings>,
    written_files: bool,
}

#[derive(Debug, Clone)]
struct InvalidSettings {
    message: Arc<str>,
    throw_on_error: bool,
}

impl fmt::Debug for AutoCompaction {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AutoCompaction")
            .field("settings", &self.settings)
            .field("written_files", &self.written_files)
            .finish_non_exhaustive()
    }
}

impl AutoCompaction {
    /// Returns nothing for a session without the state of auto compaction.
    pub(crate) fn from_session(config: &SessionConfig) -> Option<Self> {
        let state = config.get_extension::<DeltaAutoCompaction>()?;
        let settings = Settings::from_session(config)
            .map(Arc::new)
            .map_err(|e| InvalidSettings {
                message: e.to_string().into(),
                throw_on_error: Settings::throw_on_error_from_session(config),
            });
        Some(Self {
            state,
            jobs: config.get_extension::<PostCommitJobs>(),
            settings,
            written_files: false,
        })
    }

    /// Marks a commit that adds the files that its statement wrote.
    pub(crate) fn with_written_files(mut self) -> Self {
        self.written_files = true;
        self
    }

    /// Counts the files that a commit adds and removes, then asks for a compaction after the
    /// statement when the commit adds files that the statement wrote. It runs after the commit,
    /// so it does not fail: the job reports its own errors when it runs.
    pub(crate) fn after_commit(
        &self,
        actions: &[CommitAction],
        table_id: &str,
        snapshot: Option<&DeltaSnapshot>,
        table_url: &Url,
    ) {
        let settings = match &self.settings {
            Ok(settings) => settings.as_ref(),
            Err(invalid) => {
                if self.written_files
                    && actions.iter().any(adds_written_rows)
                    && let Some(jobs) = &self.jobs
                {
                    jobs.push(Arc::new(InvalidSettingsJob(invalid.clone())));
                }
                return;
            }
        };
        if settings.record_partition_stats {
            match count_files(actions, settings.min_file_size.unwrap_or(u64::MAX)) {
                Ok(changes) => self
                    .state
                    .with_state(settings, |state| state.merge(table_id, changes)),
                Err(e) => warn!("Auto compaction did not count the files of a commit: {e}"),
            }
        }
        if !self.written_files || !actions.iter().any(adds_written_rows) {
            return;
        }
        // A commit outside a statement's job list, such as a commit of a streaming query,
        // leaves no compaction.
        let (Some(jobs), Some(snapshot)) = (&self.jobs, snapshot) else {
            return;
        };
        let enabled = settings
            .enabled
            .unwrap_or_else(|| table_enabled(snapshot.metadata().configuration()));
        if !enabled
            || (settings.modified_partitions_only
                && settings.non_blind_append
                && is_blind_append(actions))
        {
            return;
        }
        if snapshot.protocol().is_catalog_managed() {
            warn!("Auto compaction does not compact the catalog-managed table at {table_url}");
            return;
        }
        let partitions = actions
            .iter()
            .filter_map(|action| match action {
                CommitAction::Add(add) => Some(partition_key(&add.partition_values)),
                _ => None,
            })
            .collect::<IndexSet<_>>()
            .into_iter()
            .collect::<Vec<_>>();
        let Some(chosen) = self.state.with_state(settings, |state| {
            state.choose(table_id, partitions, settings)
        }) else {
            return;
        };
        let reserved = settings.modified_partitions_only && settings.reserve_partitions;
        jobs.push(Arc::new(CompactionJob {
            state: Arc::clone(&self.state),
            table_id: table_id.to_string(),
            table_url: table_url.clone(),
            reserved: if reserved { chosen.clone() } else { vec![] },
            table: TableColumns {
                schema: Arc::new(snapshot.schema().clone()),
                partition_columns: snapshot.metadata().partition_columns().to_vec(),
                column_mapping_mode: snapshot.effective_column_mapping_mode(),
            },
            options: settings.optimize_options(),
            throw_on_error: settings.throw_on_error,
            partitions: chosen,
        }));
    }
}

fn partition_key(values: &HashMap<String, Option<String>>) -> PartitionKey {
    let mut key = values
        .iter()
        .map(|(name, value)| (name.clone(), value.clone()))
        .collect::<Vec<_>>();
    key.sort_unstable();
    key
}

/// Whether an action adds a file that a statement wrote with rows. A file that a statement
/// writes has no deletion vector; a file that is added again with a deletion vector is not one.
fn adds_written_rows(action: &CommitAction) -> bool {
    match action {
        CommitAction::Add(add) => {
            add.deletion_vector.is_none() && !matches!(add.num_records(), Ok(Some(0)))
        }
        _ => false,
    }
}

fn is_blind_append(actions: &[CommitAction]) -> bool {
    actions.iter().any(|action| {
        matches!(action, CommitAction::CommitInfo(info) if info.is_blind_append == Some(true))
    })
}

/// The net change of the number of files of each partition that a commit adds and removes,
/// counting files whose size without deleted rows is at most `max_size`.
fn count_files(
    actions: &[CommitAction],
    max_size: u64,
) -> std::result::Result<IndexMap<PartitionKey, i64>, serde_json::Error> {
    let mut changes = IndexMap::<PartitionKey, i64>::new();
    for action in actions {
        let (values, change, counted) = match action {
            CommitAction::Add(add) => (Some(&add.partition_values), 1, add_counted(add, max_size)?),
            CommitAction::Remove(remove) => (
                remove.partition_values.as_ref(),
                -1,
                remove_counted(remove, max_size)?,
            ),
            _ => continue,
        };
        if counted {
            let key = values.map(partition_key).unwrap_or_default();
            *changes.entry(key).or_default() += change;
        }
    }
    changes.retain(|_, change| *change != 0);
    Ok(changes)
}

fn add_counted(add: &Add, max_size: u64) -> std::result::Result<bool, serde_json::Error> {
    let cardinality = add.deletion_vector.as_ref().map(|dv| dv.cardinality);
    logical_size_at_most(add.size, cardinality, || add.num_records(), max_size)
}

fn remove_counted(remove: &Remove, max_size: u64) -> std::result::Result<bool, serde_json::Error> {
    let cardinality = remove.deletion_vector.as_ref().map(|dv| dv.cardinality);
    logical_size_at_most(
        remove.size.unwrap_or(0),
        cardinality,
        || {
            remove
                .stats
                .as_deref()
                .map(crate::spec::actions::stats_num_records)
                .transpose()
                .map(Option::flatten)
        },
        max_size,
    )
}

/// Whether the size of a file, scaled by the share of its rows that a deletion vector keeps,
/// is at most `max_size`. The size is not scaled when the statistics have no row count.
fn logical_size_at_most(
    size: i64,
    deleted: Option<i64>,
    num_records: impl FnOnce() -> std::result::Result<Option<i64>, serde_json::Error>,
    max_size: u64,
) -> std::result::Result<bool, serde_json::Error> {
    let size = u64::try_from(size).unwrap_or(0);
    if size <= max_size {
        return Ok(true);
    }
    let (Some(deleted), Some(records)) = (deleted, num_records()?) else {
        return Ok(false);
    };
    if records <= 0 {
        return Ok(true);
    }
    let kept = (records - deleted).max(0) as f64 / records as f64;
    Ok((kept * size as f64) as u64 <= max_size)
}

/// The columns of the table that an auto compaction compacts, as of the commit.
#[derive(Debug, Clone)]
struct TableColumns {
    schema: SchemaRef,
    partition_columns: Vec<String>,
    column_mapping_mode: ColumnMappingMode,
}

/// The predicate of the partitions that an auto compaction compacts.
#[derive(Debug, Clone)]
struct CompactionPredicate {
    expr: Expr,
    schema: SchemaRef,
    sql: String,
}

impl CompactionPredicate {
    /// Returns nothing for the whole table.
    fn try_new(table: &TableColumns, partitions: &[PartitionKey]) -> Result<Option<Self>> {
        let columns = &table.partition_columns;
        if columns.is_empty() || partitions.is_empty() {
            return Ok(None);
        }
        let schema = table.schema.as_ref();
        let mut fields = Vec::with_capacity(columns.len());
        for column in columns {
            let field = schema.field_with_name(column)?;
            let physical =
                crate::schema::arrow_field_physical_name(field, table.column_mapping_mode)
                    .to_string();
            fields.push((field, physical));
        }
        let mut exprs = Vec::with_capacity(partitions.len());
        let mut sql = Vec::with_capacity(partitions.len());
        for key in partitions {
            let mut terms = Vec::with_capacity(fields.len());
            let mut term_sql = Vec::with_capacity(fields.len());
            for (field, physical) in &fields {
                let value = key
                    .iter()
                    .find(|(name, _)| name == physical)
                    .and_then(|(_, value)| value.as_deref());
                let literal =
                    crate::conversion::parse_optional_partition_value(value, field.data_type())?;
                terms.push(Expr::BinaryExpr(BinaryExpr::new(
                    Box::new(Expr::Column(Column::from_name(field.name()))),
                    Operator::IsNotDistinctFrom,
                    Box::new(Expr::Literal(literal, None)),
                )));
                let value = value.map_or_else(
                    || "NULL".to_string(),
                    |value| format!("'{}'", value.replace('\\', "\\\\").replace('\'', "\\'")),
                );
                term_sql.push(format!("`{}` <=> {value}", field.name().replace('`', "``")));
            }
            exprs.push(terms.into_iter().reduce(Expr::and).ok_or_else(|| {
                DataFusionError::Internal("a partition key has no columns".to_string())
            })?);
            sql.push(format!("({})", term_sql.join(" AND ")));
        }
        let expr = exprs.into_iter().reduce(Expr::or).ok_or_else(|| {
            DataFusionError::Internal("an auto compaction has no partitions".to_string())
        })?;
        Ok(Some(Self {
            expr,
            schema: Arc::clone(&table.schema),
            sql: sql.join(" OR "),
        }))
    }
}

/// An OPTIMIZE of the partitions of a table that auto compaction chose after a commit.
struct CompactionJob {
    state: Arc<DeltaAutoCompaction>,
    table_id: String,
    table_url: Url,
    /// The partitions to compact; none for the whole table.
    partitions: Vec<PartitionKey>,
    reserved: Vec<PartitionKey>,
    table: TableColumns,
    options: Vec<(String, String)>,
    throw_on_error: bool,
}

impl Drop for CompactionJob {
    fn drop(&mut self) {
        if !self.reserved.is_empty() {
            self.state.release(&self.table_id, &self.reserved);
        }
    }
}

#[async_trait::async_trait]
impl PostCommitJob for CompactionJob {
    async fn plan(&self, ctx: &SessionContext) -> Result<Option<Arc<dyn ExecutionPlan>>> {
        let predicate = CompactionPredicate::try_new(&self.table, &self.partitions)?;
        let catalog = ctx
            .extension::<CatalogManager>()?
            .default_catalog()
            .map_err(|e| DataFusionError::External(Box::new(e)))?;
        let call = auto_compaction_call(
            catalog.to_string(),
            self.table_url.as_str(),
            predicate.as_ref().map(|predicate| predicate.sql.clone()),
        );
        let info = SourceInfo {
            paths: vec![self.table_url.to_string()],
            lakehouse_table: None,
            schema: None,
            constraints: Default::default(),
            partition_by: vec![],
            bucket_by: None,
            sort_order: vec![],
            options: vec![OptionLayer::OptionList {
                items: self.options.clone(),
            }],
            read_case_sensitive: true,
            snapshot_pins: None,
        };
        let predicates = predicate
            .into_iter()
            .map(|predicate| LakeProcedurePredicate {
                name: "predicate".to_string(),
                expr: predicate.expr,
                schema: predicate.schema,
            })
            .collect();
        let node = DeltaMaintenanceNode::try_new(call.clone(), info, predicates)?.with_auto(true);
        let plan = ctx
            .state()
            .create_physical_plan(&LogicalPlan::Extension(Extension {
                node: Arc::new(node),
            }))
            .await?;
        Ok(Some(Arc::new(LakeProcedureExec::try_new(
            call,
            plan,
            LakeProcedureRootPlacement::Coordinator,
        )?)))
    }

    fn finish(&self, result: Result<()>) -> Result<()> {
        match result {
            Ok(()) => {
                if let Some(state) = self.state.lock().as_mut() {
                    state.mark_compacted(&self.table_id, &self.partitions);
                }
                Ok(())
            }
            Err(e) if self.throw_on_error => Err(e),
            Err(e) => {
                warn!("Auto compaction of {} failed: {e}", self.table_url);
                Ok(())
            }
        }
    }
}

/// Reports the invalid auto compaction settings of a statement that wrote to a table.
struct InvalidSettingsJob(InvalidSettings);

#[async_trait::async_trait]
impl PostCommitJob for InvalidSettingsJob {
    async fn plan(&self, _ctx: &SessionContext) -> Result<Option<Arc<dyn ExecutionPlan>>> {
        Err(plan_datafusion_err!(
            "Auto compaction settings are invalid: {}",
            self.0.message
        ))
    }

    fn finish(&self, result: Result<()>) -> Result<()> {
        match result {
            Err(e) if self.0.throw_on_error => Err(e),
            Err(e) => {
                warn!("{e}");
                Ok(())
            }
            Ok(()) => Ok(()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(value: &str) -> PartitionKey {
        vec![("p".to_string(), Some(value.to_string()))]
    }

    fn changes(entries: &[(&str, i64)]) -> IndexMap<PartitionKey, i64> {
        entries
            .iter()
            .map(|(value, change)| (key(value), *change))
            .collect()
    }

    fn stat(state: &State, table: &str, value: &str) -> Option<PartitionStat> {
        state.tables.get(table)?.get(&key(value)).copied()
    }

    #[test]
    fn merge_counts_files_and_forgets_empty_partitions() {
        let mut state = State::new(16, 64);
        state.merge("t", changes(&[("a", 3), ("b", -1)]));
        assert_eq!(
            stat(&state, "t", "a"),
            Some(PartitionStat {
                num_files: 3,
                compacted: false
            })
        );
        assert_eq!(stat(&state, "t", "b"), None);
        state.merge("t", changes(&[("a", -3)]));
        assert!(!state.tables.contains_key("t"));
        assert_eq!(state.num_partitions, 0);
    }

    #[test]
    fn merge_forgets_the_least_recently_counted_partitions_and_tables() {
        let mut state = State::new(2, 3);
        state.merge("t", changes(&[("a", 1), ("b", 1)]));
        state.merge("t", changes(&[("c", 1)]));
        assert_eq!(stat(&state, "t", "a"), None);
        assert!(stat(&state, "t", "b").is_some() && stat(&state, "t", "c").is_some());
        state.merge("u", changes(&[("a", 1), ("b", 1)]));
        assert!(!state.tables.contains_key("t"));
        assert_eq!(state.num_partitions, 2);
    }

    #[test]
    fn a_partition_qualifies_until_it_is_compacted_then_at_min_num_files() {
        let settings = Settings::default();
        let mut state = State::new(16, 64);
        state.merge("t", changes(&[("a", 1)]));
        assert_eq!(
            state.choose("t", vec![key("a")], &settings),
            Some(vec![key("a")])
        );
        assert_eq!(state.choose("t", vec![key("a")], &settings), None);
        state.release("t", &[key("a")]);
        state.mark_compacted("t", &[key("a")]);
        state.merge("t", changes(&[("a", 48)]));
        assert_eq!(state.choose("t", vec![key("a")], &settings), None);
        state.merge("t", changes(&[("a", 1)]));
        assert_eq!(
            state.choose("t", vec![key("a")], &settings),
            Some(vec![key("a")])
        );
    }

    #[test]
    fn a_partition_without_a_count_does_not_qualify() {
        let mut state = State::new(16, 64);
        assert_eq!(
            state.choose("t", vec![key("a")], &Settings::default()),
            None
        );
    }

    #[test]
    fn whole_table_compaction_waits_for_min_num_files_in_some_partition() {
        let settings = Settings {
            modified_partitions_only: false,
            min_num_files: 2,
            ..Settings::default()
        };
        let mut state = State::new(16, 64);
        state.merge("t", changes(&[("a", 1)]));
        assert_eq!(state.choose("t", vec![key("a")], &settings), None);
        state.merge("t", changes(&[("a", 1)]));
        assert_eq!(state.choose("t", vec![key("a")], &settings), Some(vec![]));
        assert!(state.reserved.is_empty());
    }

    #[test]
    fn choice_is_limited_to_max_num_modified_partitions() {
        let settings = Settings {
            max_num_modified_partitions: 2,
            ..Settings::default()
        };
        let mut state = State::new(16, 64);
        state.merge("t", changes(&[("a", 1), ("b", 1), ("c", 1)]));
        let chosen = state
            .choose("t", vec![key("a"), key("b"), key("c")], &settings)
            .unwrap_or_default();
        assert_eq!(chosen.len(), 2);
        assert_eq!(state.reserved.get("t").map(HashSet::len), Some(2));
    }

    #[test]
    fn files_count_up_to_the_minimum_file_size_without_deleted_rows() -> Result<()> {
        let stats = Some(r#"{"numRecords":10}"#.to_string());
        let add = |size, cardinality: Option<i64>| {
            CommitAction::Add(Add {
                path: format!("f{size}"),
                size,
                partition_values: HashMap::from([("p".to_string(), Some("a".to_string()))]),
                stats: stats.clone(),
                deletion_vector: cardinality.map(|cardinality| {
                    crate::spec::DeletionVectorDescriptor {
                        cardinality,
                        ..Default::default()
                    }
                }),
                ..Default::default()
            })
        };
        let actions = vec![add(50, None), add(200, None), add(200, Some(8))];
        let counted =
            count_files(&actions, 100).map_err(|e| DataFusionError::External(Box::new(e)))?;
        assert_eq!(counted.get(&key("a")), Some(&2));
        let counted =
            count_files(&actions, u64::MAX).map_err(|e| DataFusionError::External(Box::new(e)))?;
        assert_eq!(counted.get(&key("a")), Some(&3));
        Ok(())
    }

    #[test]
    fn a_compaction_job_reports_its_result_and_releases_its_reservation() -> Result<()> {
        let settings = Settings::default();
        let url =
            Url::parse("file:///tmp/t").map_err(|e| DataFusionError::External(Box::new(e)))?;
        let state = Arc::new(DeltaAutoCompaction::default());
        let choose = || state.with_state(&settings, |s| s.choose("t", vec![key("a")], &settings));
        let compacted = || {
            state
                .lock()
                .as_ref()
                .and_then(|s| stat(s, "t", "a"))
                .map(|stat| stat.compacted)
        };
        state.with_state(&settings, |s| s.merge("t", changes(&[("a", 2)])));
        for (result, throw_on_error) in [(false, false), (false, true), (true, true)] {
            let chosen = choose().ok_or_else(|| DataFusionError::Internal("no choice".into()))?;
            let job = CompactionJob {
                state: Arc::clone(&state),
                table_id: "t".to_string(),
                table_url: url.clone(),
                partitions: chosen.clone(),
                reserved: chosen,
                table: TableColumns {
                    schema: Arc::new(datafusion::arrow::datatypes::Schema::empty()),
                    partition_columns: vec![],
                    column_mapping_mode: ColumnMappingMode::None,
                },
                options: vec![],
                throw_on_error,
            };
            // The partition is reserved while the job exists.
            assert_eq!(choose(), None);
            let outcome = if result {
                Ok(())
            } else {
                Err(DataFusionError::Execution("failed".to_string()))
            };
            assert_eq!(job.finish(outcome).is_err(), !result && throw_on_error);
            assert_eq!(compacted(), Some(result));
            drop(job);
            if !result {
                // The failed job released the partition, which still qualifies.
                assert_eq!(choose(), Some(vec![key("a")]));
                state.release("t", &[key("a")]);
            }
        }
        // A compacted partition below the minimum number of files does not qualify.
        assert_eq!(choose(), None);
        Ok(())
    }

    #[test]
    fn table_properties_enable_auto_compaction() {
        let config = |entries: &[(&str, &str)]| {
            entries
                .iter()
                .map(|(k, v)| (k.to_string(), v.to_string()))
                .collect::<HashMap<_, _>>()
        };
        assert!(!table_enabled(&config(&[])));
        assert!(table_enabled(&config(&[(AUTO_COMPACT_PROPERTY, "TRUE")])));
        assert!(table_enabled(&config(&[(AUTO_OPTIMIZE_PROPERTY, "true")])));
        assert!(table_enabled(&config(&[
            (AUTO_OPTIMIZE_PROPERTY, "false"),
            (AUTO_COMPACT_PROPERTY, "true")
        ])));
        assert!(!table_enabled(&config(&[(AUTO_COMPACT_PROPERTY, "auto")])));
        assert!(!table_enabled(&config(&[(AUTO_OPTIMIZE_PROPERTY, "1")])));
    }
}
