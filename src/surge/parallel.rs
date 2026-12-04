// SPDX-License-Identifier: Apache-2.0
//
// Multi-threaded driver for the surge port. surge is by Brendan McKay and
// Christoph Steinbeck, copyright Brendan McKay; see src/surge/NOTICE. This
// file has no counterpart in surge.c, which offers only res/mod splitting.

//! Parallel generation with output in the sequential order.
//!
//! Graph enumeration runs on the calling thread (its prune hooks keep
//! per-order state, and it is a small part of the work). It hands chunks of graphs to workers,
//! each with its own colouring state. Each chunk's results are passed to the
//! consumer in chunk order, so the consumer sees exactly the sequential
//! output.

use super::colour::Phase;
use super::output::Isomer;
use super::{IsomerError, IsomerGenerator, IsomerStats, prune};
use std::collections::BTreeMap;
use std::ops::ControlFlow;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;

/// Graphs per job: enough to amortize the channel, few enough to balance.
const CHUNK: usize = 8;

type Outcome<B> = Result<(B, IsomerStats), IsomerError>;

fn add(total: &mut IsomerStats, part: &IsomerStats) {
    total.graphs += part.graphs;
    total.graphs_accepted += part.graphs_accepted;
    total.coloured_graphs += part.coloured_graphs;
    total.molecules_before_aromatic += part.molecules_before_aromatic;
    total.molecules += part.molecules;
}

fn difference(after: &IsomerStats, before: &IsomerStats) -> IsomerStats {
    IsomerStats {
        graphs: after.graphs - before.graphs,
        graphs_accepted: after.graphs_accepted - before.graphs_accepted,
        coloured_graphs: after.coloured_graphs - before.coloured_graphs,
        molecules_before_aromatic: after.molecules_before_aromatic
            - before.molecules_before_aromatic,
        molecules: after.molecules - before.molecules,
        completed: false,
    }
}

/// Hands finished chunks to the consumer in sequence order.
struct Reorder<B, C> {
    pending: BTreeMap<u64, Outcome<B>>,
    next: u64,
    consume: C,
    stats: IsomerStats,
    stopped: bool,
    error: Option<IsomerError>,
}

impl<B, C: FnMut(B) -> ControlFlow<()>> Reorder<B, C> {
    fn accept(&mut self, seq: u64, outcome: Outcome<B>) {
        self.pending.insert(seq, outcome);
        while let Some(outcome) = self.pending.remove(&self.next) {
            self.next += 1;
            if self.stopped || self.error.is_some() {
                continue;
            }
            match outcome {
                Ok((batch, stats)) => {
                    add(&mut self.stats, &stats);
                    if (self.consume)(batch).is_break() {
                        self.stopped = true;
                    }
                }
                Err(e) => self.error = Some(e),
            }
        }
    }
}

impl IsomerGenerator {
    /// Generate on `threads` worker threads (0: one per available core).
    ///
    /// `per_isomer` runs on the workers and records each isomer into a
    /// batch; `consume` receives the batches on the calling thread, in the
    /// order [`generate`](Self::generate) would have produced their isomers.
    /// Batches have no fixed size; concatenated, they are the whole output.
    /// When `consume` returns `Break`, generation stops; the statistics then
    /// count the batches consumed.
    pub fn generate_parallel<B, F, C>(
        &mut self,
        threads: usize,
        per_isomer: F,
        consume: C,
    ) -> Result<IsomerStats, IsomerError>
    where
        B: Default + Send,
        F: Fn(&Isomer<'_>, &mut B) + Sync,
        C: FnMut(B) -> ControlFlow<()>,
    {
        let threads = if threads == 0 {
            std::thread::available_parallelism().map_or(1, |n| n.get())
        } else {
            threads
        };
        let mut enumerator = self.enumerator()?;
        let (elements, formula, settings, carbon) =
            (&self.elements, &self.formula, &self.settings, self.carbon);
        let order = formula.atoms;
        let stop = AtomicBool::new(false);
        // Bounds on queued jobs and on chunks awaiting their turn.
        let max_in_flight = 4 * threads as u64;

        let (job_tx, job_rx) = mpsc::sync_channel::<(u64, Vec<usize>)>(2 * threads);
        let job_rx = Mutex::new(job_rx);
        let (result_tx, result_rx) = mpsc::channel::<(u64, Outcome<B>)>();
        std::thread::scope(|scope| {
            for _ in 0..threads {
                let (job_rx, result_tx, per_isomer, stop) =
                    (&job_rx, result_tx.clone(), &per_isomer, &stop);
                scope.spawn(move || {
                    let mut phase = Phase::new(elements, formula, settings, carbon);
                    loop {
                        let job = job_rx.lock().expect("job queue").recv();
                        let Ok((seq, rows)) = job else { break };
                        let outcome = if stop.load(Ordering::Relaxed) {
                            Ok((B::default(), IsomerStats::default()))
                        } else {
                            let before = phase.stats.clone();
                            let mut batch = B::default();
                            let mut result = Ok(());
                            for graph in rows.chunks_exact(order) {
                                let mut record = |isomer: &Isomer<'_>| {
                                    per_isomer(isomer, &mut batch);
                                    ControlFlow::Continue(())
                                };
                                if let Err(e) = phase.process(graph, &mut record) {
                                    result = Err(e);
                                    break;
                                }
                            }
                            result.map(|()| (batch, difference(&phase.stats, &before)))
                        };
                        if result_tx.send((seq, outcome)).is_err() {
                            break;
                        }
                    }
                });
            }
            drop(result_tx);

            let mut reorder = Reorder {
                pending: BTreeMap::new(),
                next: 0,
                consume,
                stats: IsomerStats::default(),
                stopped: false,
                error: None,
            };
            let mut sent = 0u64;
            let mut chunk = Vec::with_capacity(CHUNK * order);
            let mut send = |chunk: Vec<usize>, reorder: &mut Reorder<B, C>| {
                // Wait for results while too many chunks are outstanding.
                while sent - reorder.next >= max_in_flight {
                    let Ok((seq, outcome)) = result_rx.recv() else {
                        break;
                    };
                    reorder.accept(seq, outcome);
                }
                job_tx.send((sent, chunk)).expect("workers alive");
                sent += 1;
                while let Ok((seq, outcome)) = result_rx.try_recv() {
                    reorder.accept(seq, outcome);
                }
            };
            let pruner = prune::SurgePrune::new(settings);
            let enumeration_stats = enumerator.generate_pruned(pruner, |graph| {
                chunk.extend_from_slice(graph.adjacency());
                if chunk.len() == CHUNK * order {
                    send(
                        std::mem::replace(&mut chunk, Vec::with_capacity(CHUNK * order)),
                        &mut reorder,
                    );
                }
                if reorder.stopped || reorder.error.is_some() {
                    stop.store(true, Ordering::Relaxed);
                    ControlFlow::Break(())
                } else {
                    ControlFlow::Continue(())
                }
            });
            if !chunk.is_empty() && !reorder.stopped && reorder.error.is_none() {
                send(chunk, &mut reorder);
            }
            drop(send);
            drop(job_tx);
            while reorder.next < sent {
                let Ok((seq, outcome)) = result_rx.recv() else {
                    break;
                };
                reorder.accept(seq, outcome);
            }
            let enumeration_stats = enumeration_stats?;
            if let Some(e) = reorder.error {
                return Err(e);
            }
            let mut stats = reorder.stats;
            stats.completed = enumeration_stats.completed && !reorder.stopped;
            Ok(stats)
        })
    }

    /// [`count`](Self::count) on `threads` threads (0: one per core).
    pub fn count_parallel(&mut self, threads: usize) -> Result<IsomerStats, IsomerError> {
        self.generate_parallel(threads, |_, _: &mut ()| {}, |()| ControlFlow::Continue(()))
    }
}
