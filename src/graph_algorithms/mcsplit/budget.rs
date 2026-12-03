use std::time::{Duration, Instant};

/// The shared wall-clock budget expired. No incomplete optimum is returned.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SearchTimeout;

impl std::fmt::Display for SearchTimeout {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("common-subgraph search timed out")
    }
}

impl std::error::Error for SearchTimeout {}

pub(super) struct Budget {
    started: Instant,
    timeout: Option<Duration>,
}

impl Budget {
    pub(super) fn new(timeout: Option<Duration>) -> Self {
        Self {
            started: Instant::now(),
            timeout,
        }
    }

    pub(super) fn is_spent(&self) -> bool {
        self.check().is_err()
    }

    pub(super) fn check(&self) -> Result<(), SearchTimeout> {
        if self
            .timeout
            .is_some_and(|limit| self.started.elapsed() >= limit)
        {
            Err(SearchTimeout)
        } else {
            Ok(())
        }
    }
}
