/-
  KolvCore.TreeBorrows: Simplified Tree Borrows (PLDI 2025) permission model
  proving `noalias` preservation on disjoint `inout` projections, commutativity
  of shared `in` reads (`readonly nofree`), and exclusion of conflicting writes.
-/

namespace KolvCore

/-- Tree Borrows state lattice for borrow tags. -/
inductive Perm where
  | active
  | reserved
  | frozen
  | disabled
  deriving DecidableEq, Repr

inductive AccessKind where
  | read
  | write
  deriving DecidableEq, Repr

inductive RelPos where
  | child
  | foreign
  deriving DecidableEq, Repr

/-- Per-access state transition rule (PLDI 2025 Tree Borrows). -/
def transition (pos : RelPos) (acc : AccessKind) (p : Perm) : Option Perm :=
  match pos, acc, p with
  | .child, .read,  .active   => some .active
  | .child, .read,  .reserved => some .reserved
  | .child, .read,  .frozen   => some .frozen
  | .child, .read,  .disabled => none
  | .child, .write, .active   => some .active
  | .child, .write, .reserved => some .active
  | .child, .write, .frozen   => none
  | .child, .write, .disabled => none
  | .foreign, .read,  .active   => some .frozen
  | .foreign, .read,  .reserved => some .reserved
  | .foreign, .read,  .frozen   => some .frozen
  | .foreign, .read,  .disabled => some .disabled
  | .foreign, .write, .active   => some .disabled
  | .foreign, .write, .reserved => some .disabled
  | .foreign, .write, .frozen   => some .disabled
  | .foreign, .write, .disabled => some .disabled

/-- Projection path into nested struct fields / slice indices. -/
abbrev Path := List Nat

def isPrefix : Path → Path → Bool
  | [], _ => true
  | _ :: _, [] => false
  | x :: xs, y :: ys => (x == y) && isPrefix xs ys

def disjoint (p q : Path) : Prop :=
  isPrefix p q = false ∧ isPrefix q p = false

/-- Relative tree position of `accessed` with respect to tag `tagPath`.
    Disjoint sibling subtrees (`none`) do not interfere. -/
def relPosOf (tagPath accessed : Path) : Option RelPos :=
  if isPrefix tagPath accessed then some .child
  else if isPrefix accessed tagPath then some .foreign
  else none

abbrev BorrowMap := Path → Perm

/-- Applies one memory access at `accessed` across the borrow tree. -/
def stepAccess (m : BorrowMap) (accessed : Path) (acc : AccessKind) : Option BorrowMap :=
  match transition .child acc (m accessed) with
  | none => none
  | some _ =>
    some fun q =>
      match relPosOf q accessed with
      | none => m q
      | some pos =>
        match transition pos acc (m q) with
        | some p' => p'
        | none => .disabled

theorem relPosOf_disjoint (p q : Path) (hd : disjoint p q) :
    relPosOf q p = none := by
  unfold relPosOf
  simp [hd.1, hd.2]

theorem disjoint_paths_preserve_active
    (m m' : BorrowMap) (p q : Path)
    (hd : disjoint p q)
    (hq : m q = .active)
    (hstep : stepAccess m p .write = some m') :
    m' q = .active := by
  unfold stepAccess at hstep
  cases hself : transition .child .write (m p) with
  | none => simp [hself] at hstep
  | some pnew =>
    simp [hself] at hstep
    subst hstep
    dsimp only
    rw [relPosOf_disjoint p q hd]
    exact hq

theorem shared_in_reads_commute
    (pos : RelPos) (p : Perm)
    (hp : p = .frozen ∨ p = .reserved) :
    transition pos .read p = some p := by
  rcases hp with rfl | rfl <;> cases pos <;> rfl

theorem inout_excludes_foreign_write
    (m m' : BorrowMap) (parent child : Path)
    (hsub : isPrefix parent child = true)
    (hnot : isPrefix child parent = false)
    (_hpar : m parent ≠ .disabled)
    (hstep : stepAccess m parent .write = some m') :
    m' child = .disabled ∧ transition .child .read (m' child) = none ∧ transition .child .write (m' child) = none := by
  unfold stepAccess at hstep
  have htr : transition .child .write (m parent) ≠ none := by
    intro hn
    rw [hn] at hstep
    simp at hstep
  cases hself : transition .child .write (m parent) with
  | none => exact False.elim (htr hself)
  | some _ =>
    simp [hself] at hstep
    subst hstep
    have hrel : relPosOf child parent = some .foreign := by
      unfold relPosOf
      simp [hnot, hsub]
    simp only [hrel]
    cases hmc : m child <;> simp [transition]

end KolvCore
