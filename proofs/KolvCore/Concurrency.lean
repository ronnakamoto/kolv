/-
  KolvCore.Concurrency: Multi-thread data-race freedom across `parallel.scope`,
  `take` handoffs, `Shared[T]`, and `Capsule[T]` with COW-detach on `lock` return.
-/

import KolvCore.Syntax

namespace KolvCore

abbrev ThreadId := Nat
abbrev CapId := Nat

inductive LocOwnership where
  | threadOwned (tid : ThreadId)
  | scopedReadOnly (readers : List ThreadId)
  | sharedAtomic
  | capsuleGuarded (cid : CapId)
  deriving DecidableEq, Repr

structure ConcLoc where
  kind : RcKind
  rc : Nat
  owner : LocOwnership
  deriving DecidableEq, Repr

structure ConcState where
  locs : Nat → Option ConcLoc
  nextAddr : Nat
  capLocks : CapId → Option ThreadId

/-- Core data-race-freedom invariant tying `RcKind`, reference counts, and ownership disciplines. -/
def DRFState (s : ConcState) : Prop :=
  (∀ a l, s.locs a = some l → l.rc ≥ 1) ∧
  (∀ a l, s.locs a = some l →
    match l.owner with
    | .threadOwned _ => l.kind = .localNonAtomic
    | .scopedReadOnly _ => l.kind = .localNonAtomic ∨ l.kind = .staticImmortal
    | .sharedAtomic => l.kind = .sharedAtomic
    | .capsuleGuarded _ => l.kind = .capsuleMutexAtomic ∨ l.kind = .sharedAtomic) ∧
  (∀ a, a ≥ s.nextAddr → s.locs a = none)

inductive AccessEvent where
  | nonAtomicRcWrite (tid : ThreadId) (addr : Nat)
  | readOnly (tid : ThreadId) (addr : Nat)
  | atomicRc (tid : ThreadId) (addr : Nat)
  | capsuleWrite (tid : ThreadId) (cid : CapId) (addr : Nat)
  deriving DecidableEq, Repr

def CanPerform (s : ConcState) : AccessEvent → Prop
  | .nonAtomicRcWrite tid addr =>
    ∃ l, s.locs addr = some l ∧ l.owner = .threadOwned tid ∧ l.kind = .localNonAtomic
  | .readOnly tid addr =>
    ∃ l, s.locs addr = some l ∧
      (l.owner = .threadOwned tid ∨ ∃ rs, l.owner = .scopedReadOnly rs ∧ tid ∈ rs)
  | .atomicRc _ addr =>
    ∃ l, s.locs addr = some l ∧ l.kind = .sharedAtomic
  | .capsuleWrite tid cid addr =>
    ∃ l, s.locs addr = some l ∧ l.owner = .capsuleGuarded cid ∧ s.capLocks cid = some tid

def conflicting : AccessEvent → AccessEvent → Prop
  | .nonAtomicRcWrite t1 a1, .nonAtomicRcWrite t2 a2 => t1 ≠ t2 ∧ a1 = a2
  | .nonAtomicRcWrite t1 a1, .readOnly t2 a2 => t1 ≠ t2 ∧ a1 = a2
  | .readOnly t1 a1, .nonAtomicRcWrite t2 a2 => t1 ≠ t2 ∧ a1 = a2
  | .nonAtomicRcWrite t1 a1, .capsuleWrite t2 _ a2 => t1 ≠ t2 ∧ a1 = a2
  | .capsuleWrite t1 _ a1, .nonAtomicRcWrite t2 a2 => t1 ≠ t2 ∧ a1 = a2
  | .capsuleWrite t1 c1 a1, .capsuleWrite t2 c2 a2 => t1 ≠ t2 ∧ c1 = c2 ∧ a1 = a2
  | _, _ => False

/-- No two distinct threads can simultaneously issue conflicting memory or non-atomic RC accesses. -/
theorem no_non_atomic_rc_data_race
    (s : ConcState) (_hdrf : DRFState s) (e1 e2 : AccessEvent)
    (h1 : CanPerform s e1) (h2 : CanPerform s e2) :
    ¬ conflicting e1 e2 := by
  intro hconf
  cases e1 <;> cases e2 <;> simp [conflicting] at hconf
  all_goals
    rcases h1 with ⟨l1, hl1, ho1⟩
    rcases h2 with ⟨l2, hl2, ho2⟩
  · -- nonAtomic vs nonAtomic
    rcases hconf with ⟨hne, rfl⟩
    rw [hl1] at hl2
    injection hl2 with heq
    subst heq
    rw [ho1.1] at ho2
    exact hne (LocOwnership.threadOwned.inj ho2.1)
  · -- nonAtomic vs readOnly
    rcases hconf with ⟨hne, rfl⟩
    rw [hl1] at hl2
    injection hl2 with heq
    subst heq
    rcases ho2 with hown | ⟨rs, hrs, _⟩
    · rw [ho1.1] at hown
      exact hne (LocOwnership.threadOwned.inj hown)
    · rw [ho1.1] at hrs
      cases hrs
  · -- nonAtomic vs capsuleWrite
    rcases hconf with ⟨hne, rfl⟩
    rw [hl1] at hl2
    injection hl2 with heq
    subst heq
    rw [ho1.1] at ho2
    cases ho2.1
  · -- readOnly vs nonAtomic
    rcases hconf with ⟨hne, rfl⟩
    rw [hl1] at hl2
    injection hl2 with heq
    subst heq
    rcases ho1 with hown | ⟨rs, hrs, _⟩
    · rw [ho2.1] at hown
      exact hne (LocOwnership.threadOwned.inj hown).symm
    · rw [ho2.1] at hrs
      cases hrs
  · -- capsuleWrite vs nonAtomic
    rcases hconf with ⟨hne, rfl⟩
    rw [hl1] at hl2
    injection hl2 with heq
    subst heq
    rw [ho2.1] at ho1
    cases ho1.1
  · -- capsuleWrite vs capsuleWrite
    rcases hconf with ⟨hne, rfl, _⟩
    rw [ho1.2] at ho2
    exact hne (Option.some.inj ho2.2)

/-- Soundness model for `Capsule.lock` return: any copied COW buffer retained inside the capsule
    (`rc > 1` or non-local) detaches to a fresh `localNonAtomic`, `rc = 1` cell owned by `caller`. -/
def detachOnLockReturn (s : ConcState) (caller : ThreadId) (bufAddr : Nat) : ConcState × Nat :=
  let fresh := s.nextAddr
  let newLoc : ConcLoc := { kind := .localNonAtomic, rc := 1, owner := .threadOwned caller }
  let s' : ConcState :=
    { locs := fun a =>
        if a == fresh then some newLoc
        else if a == bufAddr then
          (s.locs bufAddr).map fun old => { old with rc := max 1 (old.rc - 1) }
        else s.locs a
      nextAddr := fresh + 1
      capLocks := s.capLocks }
  (s', fresh)

theorem capsule_lock_return_detach_sound
    (s : ConcState) (hdrf : DRFState s) (caller : ThreadId) (bufAddr : Nat)
    (hbuf : bufAddr < s.nextAddr) :
    let (s', retAddr) := detachOnLockReturn s caller bufAddr
    retAddr ≠ bufAddr ∧
    s'.locs retAddr = some { kind := .localNonAtomic, rc := 1, owner := .threadOwned caller } ∧
    DRFState s' := by
  dsimp [detachOnLockReturn]
  have hne : s.nextAddr ≠ bufAddr := Nat.ne_of_gt hbuf
  refine ⟨hne, ?_, ?_⟩
  · simp
  · rcases hdrf with ⟨hrc, hkind, hdom⟩
    refine ⟨?_, ?_, ?_⟩
    · intro a l ha
      by_cases haf : a = s.nextAddr
      · subst haf
        simp at ha
        subst ha
        exact Nat.le_refl 1
      · have hbf : (a == s.nextAddr) = false := beq_false_of_ne haf
        simp only [hbf, Bool.false_eq_true, ↓reduceIte] at ha
        by_cases hab : a = bufAddr
        · subst hab
          simp only [beq_self_eq_true, ↓reduceIte] at ha
          cases hold : s.locs a with
          | none => simp [hold] at ha
          | some old =>
            simp [hold] at ha
            subst ha
            exact Nat.le_max_left 1 _
        · have hbb : (a == bufAddr) = false := beq_false_of_ne hab
          simp [hbb] at ha
          exact hrc a l ha
    · intro a l ha
      by_cases haf : a = s.nextAddr
      · subst haf
        simp at ha
        subst ha
        rfl
      · have hbf : (a == s.nextAddr) = false := beq_false_of_ne haf
        simp only [hbf, Bool.false_eq_true, ↓reduceIte] at ha
        by_cases hab : a = bufAddr
        · subst hab
          simp only [beq_self_eq_true, ↓reduceIte] at ha
          cases hold : s.locs a with
          | none => simp [hold] at ha
          | some old =>
            simp [hold] at ha
            subst ha
            exact hkind a old hold
        · have hbb : (a == bufAddr) = false := beq_false_of_ne hab
          simp [hbb] at ha
          exact hkind a l ha
    · intro a ha
      dsimp only at ha ⊢
      have hgt : a ≠ s.nextAddr := by omega
      have hgtb : a ≠ bufAddr := by omega
      have h1 : (a == s.nextAddr) = false := beq_false_of_ne hgt
      have h2 : (a == bufAddr) = false := beq_false_of_ne hgtb
      simp only [h1, h2, Bool.false_eq_true, ↓reduceIte]
      exact hdom a (by omega)

/-- Thread-local non-atomic increment preserves `DRFState`. -/
def stepLocalInc (s : ConcState) (addr : Nat) : ConcState :=
  { s with
    locs := fun a =>
      if a == addr then
        (s.locs addr).map fun l => { l with rc := l.rc + 1 }
      else s.locs a }

theorem local_inc_preserves_drf (s : ConcState) (hdrf : DRFState s) (addr : Nat) :
    DRFState (stepLocalInc s addr) := by
  rcases hdrf with ⟨hrc, hkind, hdom⟩
  refine ⟨?_, ?_, ?_⟩
  · intro a l ha
    unfold stepLocalInc at ha
    dsimp only at ha
    by_cases haa : a = addr
    · subst haa
      simp only [beq_self_eq_true, ↓reduceIte] at ha
      cases hold : s.locs a with
      | none => simp [hold] at ha
      | some old =>
        simp [hold] at ha
        subst ha
        have := hrc a old hold
        dsimp only
        omega
    · have hba : (a == addr) = false := beq_false_of_ne haa
      simp [hba] at ha
      exact hrc a l ha
  · intro a l ha
    unfold stepLocalInc at ha
    dsimp only at ha
    by_cases haa : a = addr
    · subst haa
      simp only [beq_self_eq_true, ↓reduceIte] at ha
      cases hold : s.locs a with
      | none => simp [hold] at ha
      | some old =>
        simp [hold] at ha
        subst ha
        exact hkind a old hold
    · have hba : (a == addr) = false := beq_false_of_ne haa
      simp [hba] at ha
      exact hkind a l ha
  · intro a ha
    unfold stepLocalInc
    dsimp only
    by_cases haa : a = addr
    · subst haa
      simp [hdom a ha]
    · have hba : (a == addr) = false := beq_false_of_ne haa
      simp [hba, hdom a ha]

end KolvCore
