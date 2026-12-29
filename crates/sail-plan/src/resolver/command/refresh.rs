// SPDX-License-Identifier: Apache-2.0

use datafusion_common::tree_node::TreeNodeRecursion;
use datafusion_expr::LogicalPlan;
use sail_catalog::command::CatalogCommand;
use sail_catalog::manager::CatalogManager;
use sail_common::spec;
use sail_common_datafusion::catalog::TableKind;
use sail_common_datafusion::extension::SessionExtensionAccessor;
use sail_data_source::listing::table::ListingTableSource;

use crate::error::PlanResult;
use crate::resolver::PlanResolver;
use crate::resolver::state::PlanResolverState;

impl PlanResolver<'_> {
    /// Resolves `REFRESH TABLE` to the locations whose cached file listings it drops: the
    /// location of a table, or the locations of the file scans that a view reads, since Spark
    /// refreshes the relations that a view uses.
    pub(super) async fn resolve_refresh_table(
        &self,
        table: spec::ObjectName,
        state: &mut PlanResolverState,
    ) -> PlanResult<LogicalPlan> {
        let parts: Vec<String> = table.clone().into();
        let status = self
            .ctx
            .extension::<CatalogManager>()?
            .get_table_or_view(&parts)
            .await?;
        let locations = match status.kind {
            TableKind::Table { location, .. } => location.into_iter().collect(),
            TableKind::View { .. }
            | TableKind::TemporaryView { .. }
            | TableKind::GlobalTemporaryView { .. } => {
                let plan = self.resolve_row_level_table_plan(table, state).await?;
                file_scan_locations(&plan)?
            }
        };
        self.resolve_catalog_command(CatalogCommand::RefreshTable { locations })
    }

    /// Resolves `spark.catalog.refreshByPath` to the location of `path`, so that a path that is
    /// not a valid location fails instead of refreshing nothing.
    pub(super) fn resolve_refresh_by_path(&self, path: String) -> PlanResult<LogicalPlan> {
        let location = sail_data_source::resolve_table_url(path)?;
        self.resolve_catalog_command(CatalogCommand::RefreshByPath {
            path: location.to_string(),
        })
    }
}

/// The listing prefixes of the file scans in `plan`, including those in subqueries.
fn file_scan_locations(plan: &LogicalPlan) -> PlanResult<Vec<String>> {
    let mut locations = Vec::new();
    plan.apply_with_subqueries(|node| {
        if let LogicalPlan::TableScan(scan) = node
            && let Some(source) = scan.source.downcast_ref::<ListingTableSource>()
        {
            locations.extend(
                source
                    .config()
                    .table_paths
                    .iter()
                    .map(|(path, _)| path.url.as_str().to_string()),
            );
        }
        Ok(TreeNodeRecursion::Continue)
    })?;
    locations.sort();
    locations.dedup();
    Ok(locations)
}
