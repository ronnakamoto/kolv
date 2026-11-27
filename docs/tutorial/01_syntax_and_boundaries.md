# Chapter 1: Syntax, `let`/`var`, and Enforced Boundaries

Welcome to Kolv. Unlike Python—where variables implicitly alias heap objects and function arguments need no type annotations—Kolv enforces **honest boundaries**: every function signature is explicitly typed and mode-checked so errors surface locally inside one file instead of cascading across modules.

## What Changes From Python

1. **Indentation blocks end in colons (`:`):** Functions, loops, conditionals, and `with` blocks mirror Python indentation (spaces only; mixed tabs trigger `E0101`).
2. **Function signatures must be typed:** Parameters and non-unit returns require explicit `: Type` annotations (`E0201` if omitted), while **local bindings inside function bodies** use bidirectional type inference.
3. **`let` vs. `var`:** `let` declares an immutable binding; attempting to reassign or call mutating methods triggers `E0210` (`ConceptTag::ValueSemanticsAlias`). Use `var` when a local variable changes over time.
4. **No implicit numeric coercions:** Mixing `Int` and `F64` produces `E0203`; call `.to_f64()` or `.to_int()` explicitly.

```kolv
fn weighted_score(hits: Int, weight: F64) -> F64:
    var bonus = 0.5
    if hits > 10:
        bonus = 1.5
    return hits.to_f64() * weight + bonus
```

## Check-Your-Understanding Checkpoint

Before running the exercise:
- Suppose you write `fn double(x) -> Int: return x * 2`. Why does Kolv reject it (`E0201`), even though Python allows untyped `def double(x):`?
- If `let total = 0` is followed by `total += 1`, what keyword fixes the error?

## Hands-On Exercise (`ch01`)

Open `docs/tutorial/exercises/ch01_starter.kolv` and implement `normalize_points(raw: Int, bonus: Int, scale: F64) -> Int` plus `scale_bonus(raw: Int, scale: F64) -> F64`:

```sh
kolv learn check ch01 docs/tutorial/exercises/ch01_starter.kolv
kolv learn quiz 01
```
