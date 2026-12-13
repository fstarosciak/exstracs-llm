use rand::Rng;

use crate::classifier::{Classifier, Condition, Predicate};
use crate::config::Selection;
use crate::data::{AttributeKind, Schema, Value};

pub fn select_parent<R: Rng + ?Sized>(
    classifiers: &[Classifier],
    set: &[usize],
    method: Selection,
    theta_sel: f64,
    rng: &mut R,
) -> usize {
    assert!(!set.is_empty());
    match method {
        Selection::Tournament => tournament(classifiers, set, theta_sel, rng),
        Selection::Roulette => roulette(classifiers, set, rng),
    }
}

fn tournament<R: Rng + ?Sized>(
    classifiers: &[Classifier],
    set: &[usize],
    theta_sel: f64,
    rng: &mut R,
) -> usize {
    let size = ((set.len() as f64 * theta_sel).floor() as usize).clamp(1, set.len());
    let positions = rand::seq::index::sample(rng, set.len(), size);
    let mut winner = set[positions.index(0)];
    for position in positions.iter().skip(1) {
        let candidate = set[position];
        if classifiers[candidate].fitness > classifiers[winner].fitness {
            winner = candidate;
        }
    }
    winner
}

fn roulette<R: Rng + ?Sized>(classifiers: &[Classifier], set: &[usize], rng: &mut R) -> usize {
    let total: f64 = set.iter().map(|&index| classifiers[index].fitness).sum();
    if total <= 0.0 {
        return set[rng.gen_range(0..set.len())];
    }
    let threshold = rng.gen::<f64>() * total;
    let mut cumulative = 0.0;
    for &index in set {
        cumulative += classifiers[index].fitness;
        if cumulative > threshold {
            return index;
        }
    }
    set[set.len() - 1]
}

pub fn crossover<R: Rng + ?Sized>(
    first: &mut Condition,
    second: &mut Condition,
    rsl: usize,
    rng: &mut R,
) -> bool {
    let original_first_attrs: Vec<usize> =
        first.specs().iter().map(|&(attribute, _)| attribute).collect();
    let mut attributes: Vec<usize> = first
        .specs()
        .iter()
        .chain(second.specs())
        .map(|&(attribute, _)| attribute)
        .collect();
    attributes.sort_unstable();
    attributes.dedup();
    let mut changed = false;
    for attribute in attributes {
        match (
            first.get(attribute).copied(),
            second.get(attribute).copied(),
        ) {
            (Some(predicate), None) => {
                if rng.gen_bool(0.5) {
                    first.remove(attribute);
                    second.set(attribute, predicate);
                    changed = true;
                }
            }
            (None, Some(predicate)) => {
                if rng.gen_bool(0.5) {
                    second.remove(attribute);
                    first.set(attribute, predicate);
                    changed = true;
                }
            }
            (
                Some(Predicate::Interval {
                    low: first_low,
                    high: first_high,
                }),
                Some(Predicate::Interval {
                    low: second_low,
                    high: second_high,
                }),
            ) => {
                let new_min = first_low.min(second_low).min(first_high).min(second_high);
                let new_max = first_low.max(second_low).max(first_high).max(second_high);
                match rng.gen_range(0..4) {
                    0 => {
                        first.set(attribute, ordered_interval(second_low, first_high));
                        second.set(attribute, ordered_interval(first_low, second_high));
                    }
                    1 => {
                        first.set(attribute, ordered_interval(first_low, second_high));
                        second.set(attribute, ordered_interval(second_low, first_high));
                    }
                    2 => {
                        first.set(attribute, ordered_interval(new_min, new_max));
                        second.remove(attribute);
                    }
                    _ => {
                        second.set(attribute, ordered_interval(new_min, new_max));
                        first.remove(attribute);
                    }
                }
                changed = true;
            }
            _ => {}
        }
    }
    enforce_specificity_limit(first, rsl, rng);
    enforce_specificity_limit(second, rsl, rng);
    let mut second_attrs: Vec<usize> =
        second.specs().iter().map(|&(attribute, _)| attribute).collect();
    second_attrs.sort_unstable();
    if changed && original_first_attrs == second_attrs {
        changed = false;
    }
    changed
}

fn ordered_interval(low: f64, high: f64) -> Predicate {
    if low > high {
        Predicate::Interval {
            low: high,
            high: low,
        }
    } else {
        Predicate::Interval { low, high }
    }
}

pub fn enforce_specificity_limit<R: Rng + ?Sized>(
    condition: &mut Condition,
    rsl: usize,
    rng: &mut R,
) -> bool {
    let mut removed = false;
    while condition.len() > rsl {
        let position = rng.gen_range(0..condition.len());
        let attribute = condition.specs()[position].0;
        condition.remove(attribute);
        removed = true;
    }
    removed
}

pub fn mutate<R: Rng + ?Sized>(
    condition: &mut Condition,
    row: &[Value],
    schema: &Schema,
    mu: f64,
    rsl: usize,
    rng: &mut R,
) -> bool {
    let original = condition.clone();
    let n_attributes = schema.attributes.len();
    let max_steps = (n_attributes * 8).max(64);
    let mut steps = 0usize;
    while steps < max_steps && rng.gen_bool(mu) {
        steps += 1;
    }
    let len = condition.len();
    let low_lim = 1.max(len.saturating_sub(steps));
    let mut high_lim = rsl.min(len + steps);
    if len == 0 {
        high_lim = 1;
    }
    high_lim = high_lim.max(low_lim);
    let new_spec = rng.gen_range(low_lim..=high_lim);
    let specified = |condition: &Condition| -> Vec<usize> {
        condition.specs().iter().map(|&(attribute, _)| attribute).collect()
    };
    if new_spec == len && rng.gen_bool(1.0 - mu) {
        let current = specified(condition);
        let target = current[rng.gen_range(0..current.len())];
        generalize_one(condition, schema, target, rng);
        if condition.len() < n_attributes {
            let mut pick_list: Vec<usize> = (0..n_attributes)
                .filter(|attribute| condition.get(*attribute).is_none())
                .collect();
            let pick = pick_list.remove(rng.gen_range(0..pick_list.len()));
            if let Some(predicate) = Predicate::cover(&schema.attributes[pick], row[pick], rng) {
                condition.set(pick, predicate);
            }
        }
        enforce_specificity_limit(condition, rsl, rng);
    } else if new_spec > len {
        let change = new_spec - len;
        let mut pick_list: Vec<usize> = (0..n_attributes)
            .filter(|attribute| condition.get(*attribute).is_none())
            .collect();
        let amount = change.min(pick_list.len());
        for _ in 0..amount {
            let position = rng.gen_range(0..pick_list.len());
            let pick = pick_list.swap_remove(position);
            if let Some(predicate) = Predicate::cover(&schema.attributes[pick], row[pick], rng) {
                condition.set(pick, predicate);
            }
        }
    } else if new_spec < len {
        let change = len - new_spec;
        let current = specified(condition);
        let amount = change.min(current.len());
        let picks = rand::seq::index::sample(rng, current.len(), amount);
        for position in picks.iter() {
            generalize_one(condition, schema, current[position], rng);
        }
    }
    *condition != original
}

fn generalize_one<R: Rng + ?Sized>(
    condition: &mut Condition,
    schema: &Schema,
    attribute: usize,
    rng: &mut R,
) {
    let continuous = matches!(
        condition.get(attribute),
        Some(Predicate::Interval { .. })
    ) && !schema.attributes[attribute].is_discrete();
    if !continuous || rng.gen_bool(0.5) {
        condition.remove(attribute);
    } else {
        mutate_continuous(condition, &schema.attributes[attribute], attribute, rng);
    }
}

fn mutate_continuous<R: Rng + ?Sized>(
    condition: &mut Condition,
    attribute: &crate::data::Attribute,
    index: usize,
    rng: &mut R,
) {
    let Some(Predicate::Interval { low, high }) = condition.get(index).copied() else {
        return;
    };
    let range = attribute.range();
    let mutate_range = rng.gen::<f64>() * 0.5 * range;
    let (new_low, new_high) = if rng.gen_bool(0.5) {
        if rng.gen_bool(0.5) {
            (low + mutate_range, high)
        } else {
            (low - mutate_range, high)
        }
    } else if rng.gen_bool(0.5) {
        (low, high + mutate_range)
    } else {
        (low, high - mutate_range)
    };
    condition.set(index, ordered_interval(new_low, new_high));
}

pub fn range_check(condition: &mut Condition, schema: &Schema) {
    let mut index = 0;
    while index < condition.len() {
        let attribute = condition.specs()[index].0;
        let definition = &schema.attributes[attribute];
        if definition.is_discrete() {
            index += 1;
            continue;
        }
        let Some(Predicate::Interval { low, high }) = condition.get(attribute).copied() else {
            index += 1;
            continue;
        };
        let (true_min, true_max) = match &definition.kind {
            AttributeKind::Continuous { min, max } => (*min, *max),
            AttributeKind::Discrete { .. } => (0.0, 0.0),
        };
        let buffer = (true_max - true_min) * 0.1;
        if low <= true_min && high >= true_max {
            condition.remove(attribute);
            return;
        } else if low + buffer < true_min {
            condition.set(
                attribute,
                Predicate::Interval {
                    low: true_min - buffer,
                    high,
                },
            );
        } else if high - buffer > true_max {
            condition.set(
                attribute,
                Predicate::Interval {
                    low,
                    high: true_min + buffer,
                },
            );
        }
        index += 1;
    }
}

#[cfg(test)]
mod tests {
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;

    use super::*;
    use crate::classifier::Origin;
    use crate::data::{Attribute, AttributeKind};

    fn classifier(id: u64, fitness: f64) -> Classifier {
        Classifier {
            id,
            condition: Condition::new(),
            class: 0,
            numerosity: 1,
            experience: 0,
            correct_count: 0,
            accuracy: 0.0,
            fitness,
            avg_match_set_size: 1.0,
            ga_timestamp: 0,
            birth_iteration: 0,
            origin: Origin::Covering,
            external_id: None,
            parents: Vec::new(),
            seed_lineage: Vec::new(),
        }
    }

    fn population(fitnesses: &[f64]) -> Vec<Classifier> {
        fitnesses
            .iter()
            .enumerate()
            .map(|(id, &fitness)| classifier(id as u64, fitness))
            .collect()
    }

    fn discrete(name: &str, values: &[&str]) -> Attribute {
        Attribute {
            name: name.to_string(),
            kind: AttributeKind::Discrete {
                values: values.iter().map(|value| value.to_string()).collect(),
            },
        }
    }

    fn continuous(name: &str, min: f64, max: f64) -> Attribute {
        Attribute {
            name: name.to_string(),
            kind: AttributeKind::Continuous { min, max },
        }
    }

    fn schema() -> Schema {
        Schema {
            attributes: vec![
                discrete("a0", &["x", "y", "z"]),
                continuous("a1", 0.0, 10.0),
                discrete("a2", &["p", "q"]),
                continuous("a3", -5.0, 5.0),
                continuous("a4", 0.0, 1.0),
            ],
            class_column: "class".to_string(),
            classes: vec!["no".to_string(), "yes".to_string()],
        }
    }

    fn row() -> Vec<Value> {
        vec![
            Value::Discrete(1),
            Value::Continuous(4.0),
            Value::Discrete(0),
            Value::Continuous(-1.5),
            Value::Missing,
        ]
    }

    fn row_without_missing() -> Vec<Value> {
        let mut row = row();
        row[4] = Value::Continuous(0.15);
        row
    }

    fn first_parent() -> Condition {
        Condition::from_specs(vec![
            (0, Predicate::Equals(1)),
            (
                1,
                Predicate::Interval {
                    low: 2.0,
                    high: 6.0,
                },
            ),
            (
                3,
                Predicate::Interval {
                    low: -3.0,
                    high: 0.0,
                },
            ),
        ])
    }

    fn second_parent() -> Condition {
        Condition::from_specs(vec![
            (
                1,
                Predicate::Interval {
                    low: 3.5,
                    high: 9.0,
                },
            ),
            (2, Predicate::Equals(0)),
            (
                3,
                Predicate::Interval {
                    low: -2.0,
                    high: 1.0,
                },
            ),
            (
                4,
                Predicate::Interval {
                    low: 0.1,
                    high: 0.2,
                },
            ),
        ])
    }

    fn intervals_ordered(condition: &Condition) -> bool {
        condition
            .specs()
            .iter()
            .all(|(_, predicate)| match predicate {
                Predicate::Interval { low, high } => low <= high,
                Predicate::Equals(_) => true,
            })
    }

    #[test]
    fn tournament_with_full_theta_picks_max_fitness() {
        let classifiers = population(&[0.1, 0.9, 0.5, 0.3, 0.9]);
        for seed in 0..50 {
            let mut rng = ChaCha8Rng::seed_from_u64(seed);
            let all = [0, 1, 2, 3];
            assert_eq!(
                select_parent(&classifiers, &all, Selection::Tournament, 1.0, &mut rng),
                1
            );
            let subset = [0, 2, 3];
            assert_eq!(
                select_parent(&classifiers, &subset, Selection::Tournament, 1.0, &mut rng),
                2
            );
        }
    }

    #[test]
    fn tournament_returns_member_of_set() {
        let classifiers = population(&[0.1, 0.9, 0.5, 0.3, 0.7, 0.2]);
        let set = [5, 0, 3];
        let mut rng = ChaCha8Rng::seed_from_u64(3);
        for theta in [0.0, 0.2, 0.5, 0.99] {
            for _ in 0..50 {
                let chosen =
                    select_parent(&classifiers, &set, Selection::Tournament, theta, &mut rng);
                assert!(set.contains(&chosen));
            }
        }
    }

    #[test]
    fn roulette_never_picks_zero_fitness_element() {
        let classifiers = population(&[0.0, 0.5, 0.0, 0.25, 0.0]);
        let set = [0, 1, 2, 3, 4];
        let mut rng = ChaCha8Rng::seed_from_u64(11);
        let mut seen = [0usize; 5];
        for _ in 0..2000 {
            seen[select_parent(&classifiers, &set, Selection::Roulette, 0.5, &mut rng)] += 1;
        }
        assert_eq!(seen[0], 0);
        assert_eq!(seen[2], 0);
        assert_eq!(seen[4], 0);
        assert!(seen[1] > seen[3]);
        assert!(seen[3] > 0);
    }

    #[test]
    fn roulette_with_zero_total_picks_uniformly_from_set() {
        let classifiers = population(&[0.0, 0.0, 0.0, 0.0]);
        let set = [1, 3];
        let mut rng = ChaCha8Rng::seed_from_u64(5);
        let mut seen = [0usize; 4];
        for _ in 0..200 {
            seen[select_parent(&classifiers, &set, Selection::Roulette, 0.5, &mut rng)] += 1;
        }
        assert_eq!(seen[0] + seen[2], 0);
        assert!(seen[1] > 0 && seen[3] > 0);
    }

    #[test]
    #[should_panic]
    fn select_parent_rejects_empty_set() {
        let classifiers = population(&[1.0]);
        let mut rng = ChaCha8Rng::seed_from_u64(0);
        select_parent(&classifiers, &[], Selection::Tournament, 0.5, &mut rng);
    }

    #[test]
    fn crossover_keeps_intervals_ordered_and_reports_changes() {
        let total = first_parent().len() + second_parent().len();
        let mut any_change = false;
        for seed in 0..200 {
            let mut rng = ChaCha8Rng::seed_from_u64(seed);
            let mut first = first_parent();
            let mut second = second_parent();
            let changed = crossover(&mut first, &mut second, 5, &mut rng);
            any_change |= changed;
            assert!(first.len() + second.len() <= total);
            assert!(first.len() <= 5 && second.len() <= 5);
            assert!(intervals_ordered(&first));
            assert!(intervals_ordered(&second));
        }
        assert!(any_change);
    }

    #[test]
    fn crossover_keeps_intervals_ordered() {
        for seed in 0..100 {
            let mut rng = ChaCha8Rng::seed_from_u64(seed);
            let mut first = Condition::from_specs(vec![(
                1,
                Predicate::Interval {
                    low: 0.0,
                    high: 1.0,
                },
            )]);
            let mut second = Condition::from_specs(vec![(
                1,
                Predicate::Interval {
                    low: 2.0,
                    high: 3.0,
                },
            )]);
            crossover(&mut first, &mut second, 5, &mut rng);
            assert!(intervals_ordered(&first));
            assert!(intervals_ordered(&second));
        }
    }

    #[test]
    fn crossover_with_identical_parents_only_swaps_or_merges() {
        for seed in 0..100 {
            let mut rng = ChaCha8Rng::seed_from_u64(seed);
            let mut first = first_parent();
            let mut second = first_parent();
            crossover(&mut first, &mut second, 5, &mut rng);
            assert!(intervals_ordered(&first));
            assert!(intervals_ordered(&second));
        }
    }

    #[test]
    fn crossover_can_move_attributes_between_parents() {
        let mut moved = false;
        for seed in 0..200 {
            let mut rng = ChaCha8Rng::seed_from_u64(seed);
            let mut first = first_parent();
            let mut second = second_parent();
            crossover(&mut first, &mut second, 5, &mut rng);
            moved |= first != first_parent() || second != second_parent();
        }
        assert!(moved);
    }

    #[test]
    fn crossover_leaves_kind_mismatch_untouched_without_rng() {
        let mut rng = ChaCha8Rng::seed_from_u64(9);
        let mut first = Condition::from_specs(vec![(0, Predicate::Equals(1))]);
        let mut second = Condition::from_specs(vec![(
            0,
            Predicate::Interval {
                low: 0.0,
                high: 1.0,
            },
        )]);
        let (first_before, second_before) = (first.clone(), second.clone());
        assert!(!crossover(&mut first, &mut second, 5, &mut rng));
        assert_eq!(first, first_before);
        assert_eq!(second, second_before);
        assert_eq!(rng.gen::<u64>(), ChaCha8Rng::seed_from_u64(9).gen::<u64>());
    }

    #[test]
    fn enforce_specificity_limit_trims_to_rsl() {
        let original = Condition::from_specs(vec![
            (0, Predicate::Equals(1)),
            (
                1,
                Predicate::Interval {
                    low: 2.0,
                    high: 6.0,
                },
            ),
            (2, Predicate::Equals(0)),
            (
                3,
                Predicate::Interval {
                    low: -3.0,
                    high: 0.0,
                },
            ),
            (
                4,
                Predicate::Interval {
                    low: 0.1,
                    high: 0.2,
                },
            ),
        ]);
        for seed in 0..50 {
            let mut rng = ChaCha8Rng::seed_from_u64(seed);
            let mut condition = original.clone();
            assert!(enforce_specificity_limit(&mut condition, 2, &mut rng));
            assert_eq!(condition.len(), 2);
            for (attribute, predicate) in condition.specs() {
                assert_eq!(original.get(*attribute), Some(predicate));
            }
        }
        let mut rng = ChaCha8Rng::seed_from_u64(0);
        let mut condition = original.clone();
        assert!(!enforce_specificity_limit(&mut condition, 5, &mut rng));
        assert!(!enforce_specificity_limit(&mut condition, 9, &mut rng));
        assert_eq!(condition, original);
        assert!(enforce_specificity_limit(&mut condition, 0, &mut rng));
        assert!(condition.is_empty());
    }

    #[test]
    fn mutate_with_zero_rate_keeps_specificity_like_scikit() {
        let schema = schema();
        let row = row_without_missing();
        for seed in 0..50 {
            let mut rng = ChaCha8Rng::seed_from_u64(seed);
            let mut condition = first_parent();
            let before = condition.clone();
            mutate(&mut condition, &row, &schema, 0.0, 5, &mut rng);
            assert!(condition.len() == before.len() || condition.len() == before.len() + 1);
            assert!(condition.len() <= 5);
            assert!(intervals_ordered(&condition));
            let mut empty = Condition::new();
            mutate(&mut empty, &row, &schema, 0.0, 5, &mut rng);
            assert_eq!(empty.len(), 1);
        }
    }

    #[test]
    fn mutate_with_high_rate_respects_rsl_and_keeps_intervals_ordered() {
        let schema = schema();
        let row = row_without_missing();
        let starts = [
            (Condition::new(), 1),
            (Condition::new(), 2),
            (first_parent(), 3),
            (first_parent(), 5),
            (second_parent(), 4),
        ];
        for seed in 0..100 {
            let mut rng = ChaCha8Rng::seed_from_u64(seed);
            for (start, rsl) in &starts {
                let mut condition = start.clone();
                for _ in 0..10 {
                    let before = condition.clone();
                    let changed = mutate(&mut condition, &row, &schema, 0.9, *rsl, &mut rng);
                    assert_eq!(changed, condition != before);
                    assert!(condition.len() <= *rsl);
                    assert!(intervals_ordered(&condition));
                }
            }
        }
    }

    #[test]
    fn mutate_can_generalise_and_specify() {
        let schema = schema();
        let row = row_without_missing();
        let start = Condition::from_specs(vec![(0, Predicate::Equals(1)), (2, Predicate::Equals(0))]);
        let mut saw_shorter = false;
        let mut saw_longer = false;
        for seed in 0..200 {
            let mut rng = ChaCha8Rng::seed_from_u64(seed);
            let mut condition = start.clone();
            mutate(&mut condition, &row, &schema, 0.9, 4, &mut rng);
            saw_shorter |= condition.len() < start.len();
            saw_longer |= condition.len() > start.len();
        }
        assert!(saw_shorter);
        assert!(saw_longer);
    }

    #[test]
    fn range_check_removes_interval_enclosing_the_whole_domain() {
        let schema = schema();
        let mut condition = Condition::from_specs(vec![(
            1,
            Predicate::Interval {
                low: -1.0,
                high: 11.0,
            },
        )]);
        range_check(&mut condition, &schema);
        assert!(condition.is_empty());
        let mut condition = Condition::from_specs(vec![(
            1,
            Predicate::Interval {
                low: 2.0,
                high: 6.0,
            },
        )]);
        range_check(&mut condition, &schema);
        assert_eq!(
            condition.get(1),
            Some(&Predicate::Interval {
                low: 2.0,
                high: 6.0
            })
        );
    }

    #[test]
    fn same_seed_gives_same_results() {
        fn run(seed: u64) -> (Vec<usize>, Condition, Condition, Condition, bool) {
            let schema = schema();
            let row = row();
            let classifiers = population(&[0.2, 0.8, 0.4, 0.6, 0.1]);
            let set = [0, 1, 2, 3, 4];
            let mut rng = ChaCha8Rng::seed_from_u64(seed);
            let mut picks = Vec::new();
            for _ in 0..20 {
                picks.push(select_parent(
                    &classifiers,
                    &set,
                    Selection::Tournament,
                    0.4,
                    &mut rng,
                ));
                picks.push(select_parent(
                    &classifiers,
                    &set,
                    Selection::Roulette,
                    0.4,
                    &mut rng,
                ));
            }
            let mut first = first_parent();
            let mut second = second_parent();
            crossover(&mut first, &mut second, 5, &mut rng);
            let mut child = first.clone();
            for _ in 0..5 {
                mutate(&mut child, &row, &schema, 0.5, 4, &mut rng);
            }
            let trimmed = enforce_specificity_limit(&mut second, 1, &mut rng);
            (picks, first, second, child, trimmed)
        }
        assert_eq!(run(42), run(42));
        assert_eq!(run(7), run(7));
    }
}
