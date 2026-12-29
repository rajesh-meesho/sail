// SPDX-License-Identifier: Apache-2.0

//! Conversion of dates and timestamps from the hybrid calendar, which is Julian before
//! 1582-10-15 and Gregorian from then on, to the proleptic Gregorian calendar, with the results
//! of `rebaseJulianToGregorianDays` and `rebaseJulianToGregorianMicros` in Spark's
//! `RebaseDateTime`.

use std::collections::HashMap;
use std::str::FromStr;
use std::sync::LazyLock;

use chrono::{DateTime, LocalResult, Offset, TimeZone};
use chrono_tz::{OffsetComponents, Tz};
use datafusion::common::{Result, exec_datafusion_err};
use serde::Deserialize;

const SECONDS_PER_DAY: i64 = 86_400;
const MICROS_PER_SECOND: i64 = 1_000_000;

// SPDX-SnippetBegin
// SPDX-License-Identifier: Apache-2.0
// SPDX-SnippetComment: Credit: https://github.com/apache/spark/blob/v3.5.4/sql/api/src/main/scala/org/apache/spark/sql/catalyst/util/RebaseDateTime.scala#L70-L84
/// The days since the epoch, counted in the hybrid calendar, at which the difference to the
/// proleptic Gregorian calendar changes, from 0001-01-01 on.
const SWITCH_DAYS: [i32; 14] = [
    -719164, -682945, -646420, -609895, -536845, -500320, -463795, -390745, -354220, -317695,
    -244645, -208120, -171595, -141427,
];
/// The difference in days from each switch day on.
const SWITCH_DAY_DIFFS: [i32; 14] = [2, 1, 0, -1, -2, -3, -4, -5, -6, -7, -8, -9, -10, 0];
// SPDX-SnippetEnd

/// The first day, 1582-10-15, from which the two calendars give the same days since the epoch.
pub const LAST_SWITCH_DAY: i32 = SWITCH_DAYS[SWITCH_DAYS.len() - 1];

/// The first instant, 1900-01-01T00:00:00Z, from which the two calendars give the same
/// microseconds since the epoch in every time zone of [`REBASE_TABLE`].
pub const LAST_SWITCH_MICROS: i64 = -2_208_988_800 * MICROS_PER_SECOND;

/// `java.util.TimeZone` offsets before this instant (1900-01-01T00:00:00Z) are the raw offset of
/// the zone, without local mean time.
const LEGACY_HISTORY_START_SECONDS: i64 = -2_208_988_800;

/// The instant (2025-01-01T00:00:00Z) at which the standard offset of a zone is taken as its raw
/// offset before [`LEGACY_HISTORY_START_SECONDS`].
const RAW_OFFSET_INSTANT_SECONDS: i64 = 1_735_689_600;

/// Rebases days since the epoch in the hybrid calendar.
/// Returns `None` if the result does not fit.
pub fn rebase_julian_to_gregorian_days(days: i32) -> Option<i32> {
    if days >= LAST_SWITCH_DAY {
        Some(days)
    } else if days < SWITCH_DAYS[0] {
        i32::try_from(julian_day_to_gregorian_day(i64::from(days))).ok()
    } else {
        let index = SWITCH_DAYS.partition_point(|&day| day <= days) - 1;
        Some(days + SWITCH_DAY_DIFFS[index])
    }
}

/// The day since the epoch of the proleptic Gregorian date that has the year, month and day of
/// the given day in the Julian calendar. A day that the Gregorian month does not have, such as
/// 1000-02-29, moves on to the next month.
fn julian_day_to_gregorian_day(days: i64) -> i64 {
    let (year, month, day) = julian_date(days);
    gregorian_day(year, month, 1) + day - 1
}

/// The day since the epoch of the proleptic Gregorian date that has the year, month and day of
/// the given day in the hybrid calendar, which is Julian before 1582-10-15 and Gregorian from it.
fn hybrid_day_to_gregorian_day(days: i64) -> i64 {
    if days >= i64::from(LAST_SWITCH_DAY) {
        days
    } else {
        julian_day_to_gregorian_day(days)
    }
}

/// The year (0 is 1 BC), month and day in the Julian calendar of a day since the epoch.
fn julian_date(days: i64) -> (i64, i64, i64) {
    // The algorithm counts from 4801 BC, so that the 4-year cycles start at a non-negative day
    // for all dates after it, and floor division extends it to earlier dates.
    let c = days + 2_440_588 + 32_082;
    let d = (4 * c + 3).div_euclid(1461);
    let e = c - (1461 * d).div_euclid(4);
    let m = (5 * e + 2).div_euclid(153);
    let day = e - (153 * m + 2).div_euclid(5) + 1;
    let month = m + 3 - 12 * (m / 10);
    let year = d - 4800 + m / 10;
    (year, month, day)
}

/// The day since the epoch of a proleptic Gregorian date, with year 0 for 1 BC.
fn gregorian_day(year: i64, month: i64, day: i64) -> i64 {
    let year = if month <= 2 { year - 1 } else { year };
    let era = year.div_euclid(400);
    let year_of_era = year - era * 400;
    let day_of_year = (153 * (if month > 2 { month - 3 } else { month + 9 }) + 2) / 5 + day - 1;
    let day_of_era = year_of_era * 365 + year_of_era / 4 - year_of_era / 100 + day_of_year;
    era * 146_097 + day_of_era - 719_468
}

#[derive(Deserialize)]
struct JsonRebaseRecord {
    tz: String,
    switches: Vec<i64>,
    diffs: Vec<i64>,
}

/// The instants in microseconds at which the difference between the two calendars changes in a
/// time zone, from 0001-01-01 local time on, and the difference from each of them on.
#[derive(Debug)]
struct RebaseRecord {
    switches: Vec<i64>,
    diffs: Vec<i64>,
}

impl RebaseRecord {
    fn rebase(&self, micros: i64) -> Option<i64> {
        let index = self.switches.partition_point(|&switch| switch <= micros);
        let diff = self.diffs.get(index.checked_sub(1)?)?;
        micros.checked_add(*diff)
    }
}

// SPDX-SnippetBegin
// SPDX-License-Identifier: Apache-2.0
// SPDX-SnippetComment: Credit: https://github.com/apache/spark/blob/v3.5.4/sql/api/src/main/resources/julian-gregorian-rebase-micros.json
/// Spark's rebase records by time zone ID, with switches and differences in seconds.
const REBASE_TABLE_JSON: &str = include_str!("../../data/julian-gregorian-rebase-micros.json");
// SPDX-SnippetEnd

static REBASE_TABLE: LazyLock<std::result::Result<HashMap<String, RebaseRecord>, String>> =
    LazyLock::new(|| {
        let records: Vec<JsonRebaseRecord> =
            serde_json::from_str(REBASE_TABLE_JSON).map_err(|e| e.to_string())?;
        records
            .into_iter()
            .map(|record| {
                let to_micros = |values: Vec<i64>| {
                    values
                        .into_iter()
                        .map(|value| value.checked_mul(MICROS_PER_SECOND))
                        .collect::<Option<Vec<_>>>()
                        .ok_or_else(|| format!("rebase record out of range for {}", record.tz))
                };
                let switches = to_micros(record.switches)?;
                let diffs = to_micros(record.diffs)?;
                if switches.is_empty() || switches.len() != diffs.len() {
                    return Err(format!("invalid rebase record for {}", record.tz));
                }
                Ok((record.tz, RebaseRecord { switches, diffs }))
            })
            .collect()
    });

fn rebase_table() -> Result<&'static HashMap<String, RebaseRecord>> {
    REBASE_TABLE
        .as_ref()
        .map_err(|e| exec_datafusion_err!("failed to load the calendar rebase table: {e}"))
}

/// The zone that `java.util.TimeZone` gives for an ID.
#[derive(Debug, Clone, Copy, PartialEq)]
enum LegacyZone {
    Region(Tz),
    Fixed(i64),
}

impl LegacyZone {
    /// Resolves an ID as `java.util.TimeZone.getTimeZone` does: a region ID, a three-letter ID of
    /// `java.time.ZoneId.SHORT_IDS`, or a custom `GMT` offset such as `GMT+05:30`. Any other ID
    /// gives GMT.
    fn resolve(id: &str) -> Self {
        if let Some(zone) = short_id_zone(id) {
            return zone;
        }
        if let Ok(tz) = Tz::from_str(id) {
            return Self::Region(tz);
        }
        Self::Fixed(custom_gmt_offset(id).unwrap_or(0))
    }

    /// The standard and daylight saving offsets in seconds of the zone in `java.util.TimeZone`
    /// at an instant.
    fn legacy_offsets(&self, seconds: i64) -> Option<(i64, i64)> {
        match self {
            Self::Fixed(offset) => Some((*offset, 0)),
            Self::Region(tz) => {
                let instant = if seconds < LEGACY_HISTORY_START_SECONDS {
                    RAW_OFFSET_INSTANT_SECONDS
                } else {
                    seconds
                };
                let offset =
                    tz.offset_from_utc_datetime(&DateTime::from_timestamp(instant, 0)?.naive_utc());
                let standard = offset.base_utc_offset().num_seconds();
                if seconds < LEGACY_HISTORY_START_SECONDS {
                    Some((standard, 0))
                } else {
                    Some((standard, offset.dst_offset().num_seconds()))
                }
            }
        }
    }

    /// The instant in seconds of a local time in the time zone database, as
    /// `java.time.LocalDateTime.atZone` gives it: a local time in a gap moves on by the length of
    /// the gap, and a local time in an overlap takes the later offset if `later` is set.
    fn instant(&self, local_seconds: i64, later: impl FnOnce() -> Option<bool>) -> Option<i64> {
        let tz = match self {
            Self::Fixed(offset) => return local_seconds.checked_sub(*offset),
            Self::Region(tz) => tz,
        };
        let local = DateTime::from_timestamp(local_seconds, 0)?.naive_utc();
        match tz.from_local_datetime(&local) {
            LocalResult::Single(time) => Some(time.timestamp()),
            LocalResult::Ambiguous(earlier, latest) => {
                if later()? {
                    Some(latest.timestamp())
                } else {
                    Some(earlier.timestamp())
                }
            }
            LocalResult::None => {
                let before = DateTime::from_timestamp(local_seconds - SECONDS_PER_DAY, 0)?;
                let offset = tz.offset_from_utc_datetime(&before.naive_utc()).fix();
                local_seconds.checked_sub(i64::from(offset.local_minus_utc()))
            }
        }
    }
}

/// The zones of `java.time.ZoneId.SHORT_IDS`, which `java.util.TimeZone` also takes.
fn short_id_zone(id: &str) -> Option<LegacyZone> {
    let region = match id {
        "EST" => return Some(LegacyZone::Fixed(-5 * 3600)),
        "MST" => return Some(LegacyZone::Fixed(-7 * 3600)),
        "HST" => return Some(LegacyZone::Fixed(-10 * 3600)),
        "ACT" => Tz::Australia__Darwin,
        "AET" => Tz::Australia__Sydney,
        "AGT" => Tz::America__Argentina__Buenos_Aires,
        "ART" => Tz::Africa__Cairo,
        "AST" => Tz::America__Anchorage,
        "BET" => Tz::America__Sao_Paulo,
        "BST" => Tz::Asia__Dhaka,
        "CAT" => Tz::Africa__Harare,
        "CNT" => Tz::America__St_Johns,
        "CST" => Tz::America__Chicago,
        "CTT" => Tz::Asia__Shanghai,
        "EAT" => Tz::Africa__Addis_Ababa,
        "ECT" => Tz::Europe__Paris,
        "IET" => Tz::America__Indiana__Indianapolis,
        "IST" => Tz::Asia__Kolkata,
        "JST" => Tz::Asia__Tokyo,
        "MIT" => Tz::Pacific__Apia,
        "NET" => Tz::Asia__Yerevan,
        "NST" => Tz::Pacific__Auckland,
        "PLT" => Tz::Asia__Karachi,
        "PNT" => Tz::America__Phoenix,
        "PRT" => Tz::America__Puerto_Rico,
        "PST" => Tz::America__Los_Angeles,
        "SST" => Tz::Pacific__Guadalcanal,
        "VST" => Tz::Asia__Ho_Chi_Minh,
        _ => return None,
    };
    Some(LegacyZone::Region(region))
}

/// The offset in seconds of a custom `java.util.TimeZone` ID: `GMT` followed by a sign and
/// `h`, `hh`, `hhmm`, `h:mm` or `hh:mm`, up to 23:59.
fn custom_gmt_offset(id: &str) -> Option<i64> {
    let rest = id.strip_prefix("GMT")?;
    let (sign, rest) = match rest.as_bytes().first()? {
        b'+' => (1, &rest[1..]),
        b'-' => (-1, &rest[1..]),
        _ => return None,
    };
    let (hours, minutes) = match rest.split_once(':') {
        Some((hours, minutes)) if (1..=2).contains(&hours.len()) && minutes.len() == 2 => {
            (hours, minutes)
        }
        Some(_) => return None,
        None if (1..=2).contains(&rest.len()) => (rest, "0"),
        None if rest.len() == 4 => rest.split_at(2),
        None => return None,
    };
    if !hours
        .bytes()
        .chain(minutes.bytes())
        .all(|b| b.is_ascii_digit())
    {
        return None;
    }
    let hours: i64 = hours.parse().ok()?;
    let minutes: i64 = minutes.parse().ok()?;
    if hours > 23 || minutes > 59 {
        return None;
    }
    Some(sign * (hours * 3600 + minutes * 60))
}

/// A time zone in which microseconds since the epoch are rebased.
#[derive(Debug)]
pub struct RebaseZone {
    record: Option<&'static RebaseRecord>,
    zone: LegacyZone,
}

impl RebaseZone {
    /// Resolves a time zone ID as Spark does: Spark's rebase record for the ID if there is one,
    /// otherwise the zone that `java.util.TimeZone` gives for it.
    pub fn try_new(id: &str) -> Result<Self> {
        let table = rebase_table()?;
        let zone = LegacyZone::resolve(id);
        let record = table.get(id).or_else(|| match (short_id_zone(id), zone) {
            (Some(_), LegacyZone::Region(tz)) => table.get(tz.name()),
            _ => None,
        });
        Ok(Self { record, zone })
    }

    /// Rebases microseconds since the epoch of a local time in the hybrid calendar in this zone.
    /// Returns `None` if the result does not fit.
    pub fn rebase_micros(&self, micros: i64) -> Option<i64> {
        if micros >= LAST_SWITCH_MICROS {
            return Some(micros);
        }
        match self.record {
            Some(record)
                if record
                    .switches
                    .first()
                    .is_some_and(|first| micros >= *first) =>
            {
                record.rebase(micros)
            }
            _ => self.rebase_micros_by_calendar(micros),
        }
    }

    /// Takes the local time of an instant in the hybrid calendar with the offsets of
    /// `java.util.TimeZone`, and gives the instant of the same local time in the proleptic
    /// Gregorian calendar with the offsets of the time zone database.
    fn rebase_micros_by_calendar(&self, micros: i64) -> Option<i64> {
        let seconds = micros.div_euclid(MICROS_PER_SECOND);
        let fraction = micros.rem_euclid(MICROS_PER_SECOND);
        let (standard, daylight) = self.zone.legacy_offsets(seconds)?;
        let local = seconds.checked_add(standard + daylight)?;
        let day = hybrid_day_to_gregorian_day(local.div_euclid(SECONDS_PER_DAY));
        let local = day
            .checked_mul(SECONDS_PER_DAY)?
            .checked_add(local.rem_euclid(SECONDS_PER_DAY))?;
        // In an overlap, the later offset applies if the zone has the same offsets a day after
        // the original instant.
        let later = || {
            Some(
                self.zone.legacy_offsets(seconds)?
                    == self.zone.legacy_offsets(seconds + SECONDS_PER_DAY)?,
            )
        };
        self.zone
            .instant(local, later)?
            .checked_mul(MICROS_PER_SECOND)?
            .checked_add(fraction)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn julian_dates_match_spark_switch_days() {
        assert_eq!(julian_date(-719164), (1, 1, 1));
        assert_eq!(julian_date(-141427), (1582, 10, 5));
        assert_eq!(julian_date(0), (1969, 12, 19));
        assert_eq!(gregorian_day(1582, 10, 15), -141427);
        assert_eq!(gregorian_day(1970, 1, 1), 0);
        assert_eq!(gregorian_day(1, 1, 1), -719162);
    }

    #[test]
    fn calendar_rebase_of_days_matches_the_switch_table() {
        for days in SWITCH_DAYS[0]..LAST_SWITCH_DAY + 1000 {
            let index = SWITCH_DAYS.partition_point(|&day| day <= days) - 1;
            let expected = days + SWITCH_DAY_DIFFS[index];
            assert_eq!(
                hybrid_day_to_gregorian_day(i64::from(days)),
                i64::from(expected),
                "{days}"
            );
            assert_eq!(rebase_julian_to_gregorian_days(days), Some(expected));
        }
    }

    #[test]
    fn days_are_rebased_as_in_spark() {
        // Julian 1582-01-01 is the proleptic Gregorian 1582-01-11.
        assert_eq!(rebase_julian_to_gregorian_days(-141704), Some(-141714));
        // Julian 1000-02-29 has no Gregorian date and becomes 1000-03-01.
        let julian = -354221;
        assert_eq!(julian_date(i64::from(julian)), (1000, 2, 29));
        assert_eq!(
            rebase_julian_to_gregorian_days(julian),
            i32::try_from(gregorian_day(1000, 3, 1)).ok()
        );
        // 1 BC-01-01 in the Julian calendar becomes the Gregorian date with the same fields.
        let julian = -719164 - 366;
        assert_eq!(julian_date(i64::from(julian)), (0, 1, 1));
        assert_eq!(
            rebase_julian_to_gregorian_days(julian),
            i32::try_from(gregorian_day(0, 1, 1)).ok()
        );
        assert_eq!(rebase_julian_to_gregorian_days(0), Some(0));
        // Results of `java.util.GregorianCalendar` as Spark's `localRebaseJulianToGregorianDays`
        // uses it.
        for (days, expected) in [
            (i32::MIN, -2147439564),
            (-1000000, -999992),
            (-800000, -799996),
            (-719530, -719528),
            (-719165, -719163),
            (-354221, -354226),
            (-141428, -141438),
        ] {
            assert_eq!(
                rebase_julian_to_gregorian_days(days),
                Some(expected),
                "{days}"
            );
        }
    }

    #[test]
    fn micros_are_rebased_as_in_spark() -> Result<()> {
        // Results of `java.util.GregorianCalendar` and `java.time` (tzdb 2023c) as Spark's
        // calendar-based `rebaseJulianToGregorianMicros` uses them.
        let cases: [(&str, [i64; 4]); 8] = [
            (
                "UTC",
                [
                    -62170156800000001,
                    -99999049600000000,
                    -12220156800000001,
                    -5000000000000000,
                ],
            ),
            (
                "Asia/Kolkata",
                [
                    -62170158208000001,
                    -99999051008000000,
                    -12219294208000001,
                    -5000001408000000,
                ],
            ),
            (
                "IST",
                [
                    -62170158208000001,
                    -99999051008000000,
                    -12219294208000001,
                    -5000001408000000,
                ],
            ),
            (
                "Europe/Paris",
                [
                    -62170153761000001,
                    -99999046561000000,
                    -12219289761000001,
                    -4999996961000000,
                ],
            ),
            (
                "PST",
                [
                    -62170157222000001,
                    -99999050022000000,
                    -12220157222000001,
                    -5000000422000000,
                ],
            ),
            (
                "EST",
                [
                    -62170156800000001,
                    -99999049600000000,
                    -12220156800000001,
                    -5000000000000000,
                ],
            ),
            (
                "GMT+05:30",
                [
                    -62170156800000001,
                    -99999049600000000,
                    -12219292800000001,
                    -5000000000000000,
                ],
            ),
            (
                "Unknown/Zone",
                [
                    -62170156800000001,
                    -99999049600000000,
                    -12220156800000001,
                    -5000000000000000,
                ],
            ),
        ];
        let micros = [
            -62170329600000001,
            -100000000000000000,
            -12219292800000001,
            -5000000000000000,
        ];
        for (id, expected) in cases {
            let zone = RebaseZone::try_new(id)?;
            for (micros, expected) in micros.into_iter().zip(expected) {
                assert_eq!(zone.rebase_micros(micros), Some(expected), "{id} {micros}");
            }
        }
        Ok(())
    }

    #[test]
    fn the_last_switch_is_the_latest_in_the_table() -> Result<()> {
        let latest = rebase_table()?
            .values()
            .filter_map(|record| record.switches.last().copied())
            .max();
        assert_eq!(latest, Some(LAST_SWITCH_MICROS));
        Ok(())
    }

    #[test]
    fn calendar_rebase_of_micros_matches_spark_records() -> Result<()> {
        let table = rebase_table()?;
        for id in [
            "UTC",
            "Asia/Kolkata",
            "America/Los_Angeles",
            "Europe/Paris",
            "Asia/Tokyo",
            "Australia/Sydney",
            "America/Sao_Paulo",
        ] {
            let record = table
                .get(id)
                .ok_or_else(|| exec_datafusion_err!("missing record for {id}"))?;
            let zone = RebaseZone::try_new(id)?;
            for (index, switch) in record.switches.iter().enumerate() {
                let end = record
                    .switches
                    .get(index + 1)
                    .copied()
                    .unwrap_or(*switch + 1);
                for micros in [*switch, (*switch + end) / 2, end - 1] {
                    assert_eq!(
                        zone.rebase_micros_by_calendar(micros),
                        Some(micros + record.diffs[index]),
                        "{id} {micros}"
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn short_ids_use_the_record_of_their_region() -> Result<()> {
        let ist = RebaseZone::try_new("IST")?;
        let kolkata = RebaseZone::try_new("Asia/Kolkata")?;
        // 1880-01-01T00:00:00 local time, written with the raw offset +05:30. The time zone
        // database has +05:21:10 for Asia/Kolkata from 1870 to 1906.
        let micros = (gregorian_day(1880, 1, 1) * SECONDS_PER_DAY - 19_800) * MICROS_PER_SECOND;
        assert_eq!(ist.rebase_micros(micros), kolkata.rebase_micros(micros));
        assert_eq!(
            ist.rebase_micros(micros),
            Some(micros + 530 * MICROS_PER_SECOND)
        );
        Ok(())
    }

    #[test]
    fn unknown_ids_are_gmt() -> Result<()> {
        assert_eq!(LegacyZone::resolve("+05:30"), LegacyZone::Fixed(0));
        assert_eq!(LegacyZone::resolve("GMT+05:30"), LegacyZone::Fixed(19_800));
        assert_eq!(LegacyZone::resolve("GMT-8"), LegacyZone::Fixed(-28_800));
        assert_eq!(LegacyZone::resolve("GMT+0530"), LegacyZone::Fixed(19_800));
        assert_eq!(LegacyZone::resolve("GMT+5:3"), LegacyZone::Fixed(0));
        let gmt = RebaseZone::try_new("Not/AZone")?;
        let utc = RebaseZone::try_new("UTC")?;
        let micros = gregorian_day(1000, 6, 15) * SECONDS_PER_DAY * MICROS_PER_SECOND;
        assert_eq!(gmt.rebase_micros(micros), utc.rebase_micros(micros));
        Ok(())
    }

    #[test]
    fn modern_micros_are_unchanged() -> Result<()> {
        let zone = RebaseZone::try_new("America/Los_Angeles")?;
        assert_eq!(zone.rebase_micros(0), Some(0));
        assert_eq!(
            zone.rebase_micros(LAST_SWITCH_MICROS),
            Some(LAST_SWITCH_MICROS)
        );
        assert_eq!(zone.rebase_micros(i64::MIN), None);
        Ok(())
    }
}
