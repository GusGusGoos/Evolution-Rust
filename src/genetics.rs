//! Genetic operators used between generations.
//!
//! Evidence: Selection.cs (RankProportional weights are the ascending-sorted
//! index; Selection.SelectBest returns the final two entries), Recombination.cs
//! (one-point crossover chooses a split in 1..len), Mutation.cs (Global mutates
//! every gene with probability 75% by adding a standard normal), and
//! Evolution.cs `CreateNewChromosomes` (keep-best copies the top two unchanged,
//! then pairs of selected parents produce two mutated children).
//!
//! The original uses UnityEngine.Random, whose sequence is not persisted in
//! save files. This module provides the same distributions through macroquad's
//! PRNG; exact stream parity with a running Unity session is not expected, but
//! the operator semantics match.

use crate::data::creature::{MutationAlgorithm, RecombinationAlgorithm, SelectionAlgorithm};
use crate::data::settings::SimulationSettings;

fn gaussian() -> f32 {
    // Box-Muller, matching GaussianPRNG (mu 0, sigma 1) in distribution.
    let mut u1 = macroquad::rand::gen_range(0.0f32, 1.0);
    let u2 = macroquad::rand::gen_range(0.0f32, 1.0);
    if u1 <= f32::EPSILON {
        u1 = f32::EPSILON;
    }
    (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
}

/// One solution in a generation: its chromosome and fitness. `fitness` may
/// carry the opt-in gait penalty; `raw_fitness` is kept for the elite slot so
/// a fast vibrator's speed genes are not lost. The gait fields are zero/false
/// when the filter is off, preserving the original selection path.
#[derive(Debug, Clone)]
pub struct Solution {
    pub chromosome: Vec<f32>,
    pub fitness: f32,
    pub raw_fitness: f32,
    pub gait_severity: f32,
    pub gait_confirmed: bool,
}

/// Weighted picker equivalent to Keiwando.RandomPicker.
struct Picker<'a> {
    entries: &'a [Solution],
    weights: Vec<f32>,
    total: f32,
}

impl<'a> Picker<'a> {
    fn new(entries: &'a [Solution], algorithm: SelectionAlgorithm) -> Self {
        let mut weights = Vec::with_capacity(entries.len());
        let mut total = 0.0;
        // `entries` is sorted ascending by fitness (the Selection constructor
        // sorts before assigning weights).
        for (i, s) in entries.iter().enumerate() {
            let w = match algorithm {
                SelectionAlgorithm::FitnessProportional => s.fitness.max(0.0),
                SelectionAlgorithm::RankProportional => i as f32,
                SelectionAlgorithm::Uniform | SelectionAlgorithm::TournamentSelection => 1.0,
            };
            total += w;
            weights.push(total);
        }
        Self {
            entries,
            weights,
            total,
        }
    }

    fn next(&mut self) -> usize {
        if self.entries.is_empty() {
            return 0;
        }
        if self.total <= 0.0 {
            return macroquad::rand::gen_range(0, self.entries.len());
        }
        let r = macroquad::rand::gen_range(0.0f32, self.total);
        pick_index(&self.weights, r)
    }
}

/// First cumulative weight strictly above `r`. The linear scan this replaces
/// compared every prefix from zero; `partition_point` is the same predicate
/// and returns the identical index, but costs O(log n) with 10k parents.
#[inline]
fn pick_index(weights: &[f32], r: f32) -> usize {
    weights
        .partition_point(|w| *w <= r)
        .min(weights.len().saturating_sub(1))
}

fn tournament(entries: &[Solution]) -> usize {
    let mut best = macroquad::rand::gen_range(0, entries.len());
    for _ in 0..2 {
        let candidate = macroquad::rand::gen_range(0, entries.len());
        if entries[candidate].fitness > entries[best].fitness {
            best = candidate;
        }
    }
    best
}

fn select(picker: &mut Picker, algorithm: SelectionAlgorithm) -> usize {
    match algorithm {
        SelectionAlgorithm::TournamentSelection => tournament(picker.entries),
        _ => picker.next(),
    }
}

fn recombine_one_point(lhs: &[f32], rhs: &[f32]) -> (Vec<f32>, Vec<f32>) {
    let len = lhs.len();
    if len < 2 {
        return (lhs.to_vec(), rhs.to_vec());
    }
    let split = macroquad::rand::gen_range(1, len);
    let mut a = Vec::with_capacity(len);
    let mut b = Vec::with_capacity(len);
    a.extend_from_slice(&lhs[..split]);
    a.extend_from_slice(&rhs[split..]);
    b.extend_from_slice(&rhs[..split]);
    b.extend_from_slice(&lhs[split..]);
    (a, b)
}

fn recombine_multi_point(lhs: &[f32], rhs: &[f32]) -> (Vec<f32>, Vec<f32>) {
    let len = lhs.len();
    let parts = len.min(5).max(1);
    let chunk = (len / parts).max(1);
    let mut a = vec![0.0; len];
    let mut b = vec![0.0; len];
    for i in 0..len {
        let take_lhs = (i / chunk) % 2 == 0;
        if take_lhs {
            a[i] = lhs[i];
            b[i] = rhs[i];
        } else {
            a[i] = rhs[i];
            b[i] = lhs[i];
        }
    }
    (a, b)
}

fn recombine_uniform(lhs: &[f32], rhs: &[f32]) -> (Vec<f32>, Vec<f32>) {
    let len = lhs.len();
    let mut a = vec![0.0; len];
    let mut b = vec![0.0; len];
    for i in 0..len {
        if macroquad::rand::gen_range(0, 2) == 0 {
            a[i] = lhs[i];
            b[i] = rhs[i];
        } else {
            a[i] = rhs[i];
            b[i] = lhs[i];
        }
    }
    (a, b)
}

fn recombine(
    lhs: &[f32],
    rhs: &[f32],
    algorithm: RecombinationAlgorithm,
) -> (Vec<f32>, Vec<f32>) {
    match algorithm {
        RecombinationAlgorithm::MultiPointCrossover => recombine_multi_point(lhs, rhs),
        RecombinationAlgorithm::UniformCrossover => recombine_uniform(lhs, rhs),
        RecombinationAlgorithm::OnePointCrossover => recombine_one_point(lhs, rhs),
    }
}

fn mutate_global(chromosome: &mut [f32]) {
    for gene in chromosome.iter_mut() {
        // Random.Range(1, 100) > 25 mutates 74 of the 99 possible integers.
        if macroquad::rand::gen_range(1, 100) > 25 {
            *gene += gaussian();
        }
    }
}

fn mutate_chunk(chromosome: &mut [f32]) {
    if chromosome.len() < 2 {
        return;
    }
    let start = macroquad::rand::gen_range(0, chromosome.len() - 1);
    // The decompiled original computes `num2` as the min of a clamped length
    // and a random count, then iterates [start, num2) -- an off-by-one that is
    // preserved here because it changes which genes are touched.
    let span = macroquad::rand::gen_range(2, 15);
    let end = span.min((chromosome.len() - start).saturating_sub(3).max(0));
    for i in start..end {
        chromosome[i] += gaussian();
    }
}

fn mutate_inversion(chromosome: &mut [f32]) {
    if chromosome.len() < 2 {
        return;
    }
    let start = macroquad::rand::gen_range(0, chromosome.len() - 1);
    let end = macroquad::rand::gen_range(start, chromosome.len() - 1);
    let mid = (start + end) / 2;
    for i in start..=mid {
        let j = end - i + start;
        chromosome.swap(i, j);
    }
}

fn mutate(chromosome: &mut [f32], algorithm: MutationAlgorithm) {
    match algorithm {
        MutationAlgorithm::Chunk => mutate_chunk(chromosome),
        MutationAlgorithm::Global => mutate_global(chromosome),
        MutationAlgorithm::Inversion => mutate_inversion(chromosome),
    }
}

/// Build the next generation's chromosomes exactly like
/// `Evolution.CreateNewChromosomes`.
pub fn next_generation(
    solutions: &[Solution],
    settings: &SimulationSettings,
) -> Vec<Vec<f32>> {
    next_generation_inner(solutions.to_vec(), settings, false)
}

/// V4 gait-aware selection. With the filter on, confirmed productive
/// vibrators leave the parent pool when at least two clean creatures exist.
/// This is the part that changes ranking: a multiplicative fitness factor is
/// inert under the default rank selection because it preserves the order of
/// the top contenders. The elite pair keeps the best clean creature and the
/// best overall raw creature (if different), so speed genes survive.
pub fn next_generation_with_gait(
    solutions: &[Solution],
    settings: &SimulationSettings,
    filter_on: bool,
) -> Vec<Vec<f32>> {
    if !filter_on {
        return next_generation(solutions, settings);
    }
    next_generation_inner(solutions.to_vec(), settings, true)
}

fn next_generation_inner(
    mut sorted: Vec<Solution>,
    settings: &SimulationSettings,
    gait_gate: bool,
) -> Vec<Vec<f32>> {
    // Selection sorts ascending by fitness before weighting.
    sorted.sort_by(|a, b| {
        a.fitness
            .partial_cmp(&b.fitness)
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let size = settings.population_size.max(1) as usize;
    let clean_count = sorted.iter().filter(|s| !s.gait_confirmed).count();
    let gated = gait_gate && clean_count >= 2;
    let mut result: Vec<Vec<f32>> = Vec::with_capacity(size);
    if settings.keep_best_creatures {
        if gated && clean_count < sorted.len() {
            // Best clean by penalised fitness, then the best raw creature so
            // a fast vibrator's genome can still be recombined.
            if let Some(best_clean) = sorted.iter().rev().find(|s| !s.gait_confirmed) {
                result.push(best_clean.chromosome.clone());
            }
            if let Some(best_raw) = sorted.iter().max_by(|a, b| {
                a.raw_fitness
                    .partial_cmp(&b.raw_fitness)
                    .unwrap_or(std::cmp::Ordering::Equal)
            }) {
                if result.first().map_or(true, |c| c != &best_raw.chromosome) {
                    result.push(best_raw.chromosome.clone());
                }
            }
        } else {
            // SelectBest(2) returns the last two entries in reverse order: the
            // fittest first, then the runner-up.
            for i in 0..2.min(sorted.len()) {
                result.push(sorted[sorted.len() - 1 - i].chromosome.clone());
            }
        }
    }

    let pool: Vec<Solution> = if gated {
        sorted
            .iter()
            .filter(|s| !s.gait_confirmed)
            .cloned()
            .collect()
    } else {
        sorted
    };
    let mut picker = Picker::new(&pool, settings.selection_algorithm);
    let mut pair = [Vec::new(), Vec::new()];
    let mut index = result.len();
    while index < size {
        let a = select(&mut picker, settings.selection_algorithm);
        let b = select(&mut picker, settings.selection_algorithm);
        let (mut child_a, mut child_b) = recombine(
            &pool[a].chromosome,
            &pool[b].chromosome,
            settings.recombination_algorithm,
        );
        // Mutated() applies the mutation rate once per child.
        for child in [&mut child_a, &mut child_b] {
            if macroquad::rand::gen_range(0.0f32, 100.0) < settings.mutation_rate * 100.0 {
                mutate(child, settings.mutation_algorithm);
            }
        }
        pair[0] = child_a;
        pair[1] = child_b;
        result.push(std::mem::take(&mut pair[0]));
        index += 1;
        if index < size {
            result.push(std::mem::take(&mut pair[1]));
            index += 1;
        }
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    fn solution(fitness: f32, seed: f32) -> Solution {
        Solution {
            chromosome: vec![seed; 8],
            fitness,
            raw_fitness: fitness,
            gait_severity: 0.0,
            gait_confirmed: false,
        }
    }

    fn gait_solution(fitness: f32, raw: f32, seed: f32, confirmed: bool) -> Solution {
        Solution {
            chromosome: vec![seed; 8],
            fitness,
            raw_fitness: raw,
            gait_severity: if confirmed { 1.0 } else { 0.0 },
            gait_confirmed: confirmed,
        }
    }

    #[test]
    fn keep_best_copies_top_two_in_order() {
        let settings = SimulationSettings {
            population_size: 6,
            keep_best_creatures: true,
            ..Default::default()
        };
        let solutions = vec![
            solution(0.1, 1.0),
            solution(0.9, 2.0),
            solution(0.5, 3.0),
            solution(0.3, 4.0),
        ];
        let next = next_generation(&solutions, &settings);
        assert_eq!(next.len(), 6);
        assert_eq!(next[0], vec![2.0; 8]);
        assert_eq!(next[1], vec![3.0; 8]);
    }

    #[test]
    fn gait_gate_keeps_best_clean_and_best_raw_elites() {
        let settings = SimulationSettings {
            population_size: 6,
            keep_best_creatures: true,
            ..Default::default()
        };
        let solutions = vec![
            gait_solution(0.9, 0.9, 1.0, false),
            gait_solution(0.2, 1.0, 2.0, true),
            gait_solution(0.3, 0.3, 3.0, false),
            gait_solution(0.1, 0.1, 4.0, true),
        ];
        let next = next_generation_with_gait(&solutions, &settings, true);
        assert_eq!(next.len(), 6);
        assert_eq!(next[0], vec![1.0; 8], "elite must be the best clean");
        assert_eq!(
            next[1],
            vec![2.0; 8],
            "second elite must keep the fastest raw genome"
        );
    }

    #[test]
    fn gait_gate_all_clean_keeps_original_elites() {
        let settings = SimulationSettings {
            population_size: 6,
            keep_best_creatures: true,
            ..Default::default()
        };
        let solutions = vec![
            solution(0.1, 1.0),
            solution(0.9, 2.0),
            solution(0.5, 3.0),
            solution(0.3, 4.0),
        ];
        let plain = next_generation(&solutions, &settings);
        let gated = next_generation_with_gait(&solutions, &settings, true);
        assert_eq!(gated[0], plain[0]);
        assert_eq!(gated[1], plain[1]);
    }

    #[test]
    fn gait_gate_falls_back_with_one_clean_creature() {
        let settings = SimulationSettings {
            population_size: 4,
            keep_best_creatures: true,
            ..Default::default()
        };
        let solutions = vec![
            gait_solution(0.9, 1.0, 1.0, true),
            gait_solution(0.5, 0.5, 2.0, false),
            gait_solution(0.3, 0.8, 3.0, true),
        ];
        let next = next_generation_with_gait(&solutions, &settings, true);
        // The gate needs two clean parents, so the original top-two order is
        // kept and a clean mutant can still be selected normally.
        assert_eq!(next[0], vec![1.0; 8]);
        assert_eq!(next[1], vec![2.0; 8]);
    }

    #[test]
    fn gait_gate_all_confirmed_falls_back_without_panic() {
        let settings = SimulationSettings {
            population_size: 4,
            keep_best_creatures: true,
            ..Default::default()
        };
        let solutions = vec![
            gait_solution(0.9, 0.9, 1.0, true),
            gait_solution(0.5, 0.5, 2.0, true),
            gait_solution(0.3, 0.3, 3.0, true),
        ];
        let next = next_generation_with_gait(&solutions, &settings, true);
        assert_eq!(next.len(), 4);
        assert_eq!(next[0], vec![1.0; 8]);
        assert_eq!(next[1], vec![2.0; 8]);
        assert!(next.iter().all(|c| c.iter().all(|g| g.is_finite())));
    }

    #[test]
    fn one_point_crossover_preserves_gene_multiset() {
        let lhs: Vec<f32> = (0..20).map(|i| i as f32).collect();
        let rhs: Vec<f32> = (100..120).map(|i| i as f32).collect();
        for _ in 0..50 {
            let (a, b) = recombine_one_point(&lhs, &rhs);
            assert_eq!(a.len(), 20);
            assert_eq!(b.len(), 20);
            for i in 0..20 {
                assert!(a[i] == lhs[i] || a[i] == rhs[i]);
                assert!(b[i] == lhs[i] || b[i] == rhs[i]);
            }
        }
    }

    #[test]
    fn picker_binary_search_matches_the_linear_scan() {
        let weights = [0.0f32, 1.0, 3.0, 6.0, 10.0];
        for r in [-1.0, 0.0, 0.5, 1.0, 2.0, 3.0, 4.5, 6.0, 9.99, 10.0] {
            let expected = weights
                .iter()
                .position(|w| *w > r)
                .unwrap_or(weights.len() - 1);
            assert_eq!(pick_index(&weights, r), expected, "r = {r}");
        }
        // A zero-weight leading prefix is skipped exactly like the scan.
        assert_eq!(pick_index(&[0.0, 0.0, 2.0], 0.0), 2);
        assert_eq!(pick_index(&[], 0.0), 0);
    }

    #[test]
    fn picker_weights_match_selection_cs() {
        // Sorted ascending by fitness before weighting.
        let entries = vec![
            solution(0.1, 1.0),
            solution(0.5, 2.0),
            solution(0.9, 3.0),
        ];
        let rank = Picker::new(&entries, SelectionAlgorithm::RankProportional);
        assert_eq!(rank.weights, vec![0.0, 1.0, 3.0]);
        assert!((rank.total - 3.0).abs() < 1e-6);
        let fit = Picker::new(&entries, SelectionAlgorithm::FitnessProportional);
        assert!((fit.total - 1.5).abs() < 1e-6);
        // Negative fitness clamps to zero weight.
        let neg = vec![solution(-2.0, 0.0), solution(0.4, 0.0)];
        let fit_neg = Picker::new(&neg, SelectionAlgorithm::FitnessProportional);
        assert!((fit_neg.total - 0.4).abs() < 1e-6);
        // Uniform and tournament give every entry weight 1.
        for algo in [
            SelectionAlgorithm::Uniform,
            SelectionAlgorithm::TournamentSelection,
        ] {
            let p = Picker::new(&entries, algo);
            assert_eq!(p.weights, vec![1.0, 2.0, 3.0]);
        }
    }

    #[test]
    fn uniform_and_multi_point_children_come_from_parents() {
        let lhs: Vec<f32> = (0..24).map(|i| i as f32).collect();
        let rhs: Vec<f32> = (100..124).map(|i| i as f32).collect();
        for _ in 0..50 {
            let (a, b) = recombine_uniform(&lhs, &rhs);
            assert_eq!(a.len(), 24);
            assert_eq!(b.len(), 24);
            for i in 0..24 {
                assert!(a[i] == lhs[i] || a[i] == rhs[i]);
                assert!(b[i] == lhs[i] || b[i] == rhs[i]);
                // Complementary children: each gene comes from opposite parents.
                assert!(
                    (a[i] == lhs[i] && b[i] == rhs[i])
                        || (a[i] == rhs[i] && b[i] == lhs[i])
                );
            }
            let (c, d) = recombine_multi_point(&lhs, &rhs);
            assert_eq!(c.len(), 24);
            assert_eq!(d.len(), 24);
            for i in 0..24 {
                assert!(c[i] == lhs[i] || c[i] == rhs[i]);
                assert!(d[i] == lhs[i] || d[i] == rhs[i]);
            }
        }
    }

    #[test]
    fn next_generation_size_and_zero_mutation_rate() {
        let settings = SimulationSettings {
            population_size: 7,
            keep_best_creatures: false,
            mutation_rate: 0.0,
            ..Default::default()
        };
        let solutions = vec![
            solution(0.2, 1.0),
            solution(0.8, 2.0),
            solution(0.4, 3.0),
            solution(0.6, 4.0),
        ];
        let next = next_generation(&solutions, &settings);
        assert_eq!(next.len(), 7);
        // With mutation disabled every gene still comes from a parent.
        let parents: Vec<Vec<f32>> = solutions.iter().map(|s| s.chromosome.clone()).collect();
        for child in &next {
            assert_eq!(child.len(), 8);
            for (i, g) in child.iter().enumerate() {
                assert!(
                    parents.iter().any(|p| p[i] == *g),
                    "gene {g} at {i} not from any parent"
                );
            }
        }
    }

    #[test]
    fn inversion_mutation_preserves_gene_multiset() {
        let mut chrom: Vec<f32> = (0..16).map(|i| i as f32).collect();
        let before = chrom.clone();
        mutate_inversion(&mut chrom);
        assert_eq!(chrom.len(), 16);
        let mut a = before.clone();
        let mut b = chrom.clone();
        a.sort_by(|x, y| x.partial_cmp(y).unwrap());
        b.sort_by(|x, y| x.partial_cmp(y).unwrap());
        assert_eq!(a, b);
    }
}
