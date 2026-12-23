// SPDX-License-Identifier: Apache-2.0

use crate::extension::SessionExtension;

/// The number of tasks that a worker process runs at once, on a memory pool of its own.
/// Only the sessions of worker processes have it: the workers of a local cluster share the
/// memory pool of their process.
#[derive(Debug)]
pub struct WorkerTaskSlots {
    slots: usize,
}

impl WorkerTaskSlots {
    pub fn new(slots: usize) -> Self {
        Self { slots }
    }

    pub fn slots(&self) -> usize {
        self.slots
    }
}

impl SessionExtension for WorkerTaskSlots {
    fn name() -> &'static str {
        "WorkerTaskSlots"
    }
}
