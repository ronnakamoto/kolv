/-
  KolvCore.Types: Bidirectional typing judgment, Method Bundle determinism,
  System Capless capture safety, second-class borrow non-escape, and single-shot
  lexical handler scoping.
-/

import KolvCore.Syntax

namespace KolvCore

/-- Owned value types eligible for struct fields, enum payloads, returns, and `esc fn` captures.
    Second-class borrows, non-escaping closures, and lexical handler capabilities are excluded. -/
def isOwnedValueTy : Ty → Bool
  | .int | .float64 | .bool | .unit | .str => true
  | .vec elem => isOwnedValueTy elem
  | .structTy _ => true
  | .enumTy _ => true
  | .arena elem => isOwnedValueTy elem
  | .id_ _ => true
  | .shared inner => isOwnedValueTy inner
  | .capsule inner => isOwnedValueTy inner
  | .fnTy true _ ret => isOwnedValueTy ret
  | .fnTy false _ _ => false
  | .borrow _ _ => false
  | .handlerCap _ => false

/-- Only owned values may be captured by an escaping closure (`esc fn`). -/
def capItemEscapable : CapItem → Bool
  | .ownedVal _ => true
  | .borrowIn _ | .borrowInout _ | .lexicalHandler _ => false

def CapSafe (isEsc : Bool) (caps : List CapItem) : Prop :=
  if isEsc then ∀ c ∈ caps, capItemEscapable c = true else True

/-- Every Method Bundle defines at most one arm per access mode (`in`, `inout`, `take`),
    eliminating type-based ad-hoc overloading. -/
def WellFormedBundle (b : BundleDef) : Prop :=
  ∀ a1 ∈ b.arms, ∀ a2 ∈ b.arms, a1.mode = a2.mode → a1 = a2

def lookupBundleArm (b : BundleDef) (m : PassMode) : Option BundleArm :=
  b.arms.find? (fun a => a.mode == m)

theorem bundle_dispatch_deterministic
    (b : BundleDef) (m : PassMode) (a1 a2 : BundleArm)
    (hwf : WellFormedBundle b)
    (h1 : a1 ∈ b.arms) (h2 : a2 ∈ b.arms)
    (hm1 : a1.mode = m) (hm2 : a2.mode = m) :
    a1 = a2 := by
  exact hwf a1 h1 a2 h2 (hm1.trans hm2.symm)

private theorem lookupArm_unique_list
    (arms : List BundleArm) (m : PassMode) (a : BundleArm)
    (hwf : ∀ a1 ∈ arms, ∀ a2 ∈ arms, a1.mode = a2.mode → a1 = a2)
    (ha : a ∈ arms) (hm : a.mode = m) :
    arms.find? (fun x => x.mode == m) = some a := by
  induction arms with
  | nil => simp at ha
  | cons hd tl ih =>
    simp only [List.mem_cons] at ha
    have hwf_tl : ∀ a1 ∈ tl, ∀ a2 ∈ tl, a1.mode = a2.mode → a1 = a2 := by
      intro x hx y hy hxy
      exact hwf x (List.mem_cons_of_mem hd hx) y (List.mem_cons_of_mem hd hy) hxy
    cases ha with
    | inl heq =>
      subst heq
      have hpred : (a.mode == m) = true := beq_iff_eq.mpr hm
      simp [List.find?, hpred]
    | inr hmem =>
      by_cases hhd : hd.mode = m
      · have heq : hd = a :=
          hwf hd (List.mem_cons_self ..) a (List.mem_cons_of_mem hd hmem) (hhd.trans hm.symm)
        have hpred : (a.mode == m) = true := beq_iff_eq.mpr hm
        simp [List.find?, heq, hpred]
      · have hpred : (hd.mode == m) = false := beq_false_of_ne hhd
        simp [List.find?, hpred]
        exact ih hwf_tl hmem

theorem lookupBundleArm_unique
    (b : BundleDef) (m : PassMode) (a : BundleArm)
    (hwf : WellFormedBundle b)
    (ha : a ∈ b.arms) (hm : a.mode = m) :
    lookupBundleArm b m = some a :=
  lookupArm_unique_list b.arms m a hwf ha hm

/-- Typing context mapping local variable IDs to types and tracking active lexical handler tags. -/
abbrev TyEnv := List (Nat × Ty)
abbrev HandlerCtx := List Nat

def lookupVar (env : TyEnv) (x : Nat) : Option Ty :=
  match env with
  | [] => none
  | (y, t) :: rest => if x == y then some t else lookupVar rest x

/-- Bidirectional typing and System Capless capture judgment. -/
inductive HasType : TyEnv → HandlerCtx → Expr → Ty → Prop where
  | litInt {env hctx n} :
      HasType env hctx (.litInt n) .int
  | litBool {env hctx b} :
      HasType env hctx (.litBool b) .bool
  | litUnit {env hctx} :
      HasType env hctx .litUnit .unit
  | varOwned {env hctx x t} :
      lookupVar env x = some t →
      isOwnedValueTy t = true →
      HasType env hctx (.var x) t
  | projOwned {env hctx base field mutable elemTy baseTy} :
      HasType env hctx base baseTy →
      isOwnedValueTy elemTy = true →
      HasType env hctx (.proj base field mutable) elemTy
  | allocStruct {env hctx name fields fieldTys} :
      fields.length = fieldTys.length →
      (∀ p ∈ fields.zip fieldTys, HasType env hctx p.1 p.2) →
      (∀ ty ∈ fieldTys, isOwnedValueTy ty = true) →
      HasType env hctx (.allocStruct name fields) (.structTy name)
  | allocEnum {env hctx name tag fields fieldTys} :
      fields.length = fieldTys.length →
      (∀ p ∈ fields.zip fieldTys, HasType env hctx p.1 p.2) →
      (∀ ty ∈ fieldTys, isOwnedValueTy ty = true) →
      HasType env hctx (.allocEnum name tag fields) (.enumTy name)
  | closure {env hctx isEsc caps body paramTys retTy} :
      CapSafe isEsc caps →
      isOwnedValueTy retTy = true →
      HasType env hctx body retTy →
      HasType env hctx (.closure isEsc caps body) (.fnTy isEsc paramTys retTy)
  | deferStmt {env hctx cleanup body retTy} :
      HasType env hctx cleanup .unit →
      HasType env hctx body retTy →
      isOwnedValueTy retTy = true →
      HasType env hctx (.deferStmt cleanup body) retTy
  | withHandler {env hctx tag body retTy} :
      HasType env (tag :: hctx) body retTy →
      isOwnedValueTy retTy = true →
      HasType env hctx (.withHandler tag body) retTy
  | parallelScope {env hctx tasks taskTys retTy} :
      tasks.length = taskTys.length →
      (∀ p ∈ tasks.zip taskTys, HasType env hctx p.1 p.2) →
      (∀ ty ∈ taskTys, isOwnedValueTy ty = true) →
      isOwnedValueTy retTy = true →
      HasType env hctx (.parallelScope tasks) retTy
  | capsuleLock {env hctx capExpr inner body retTy} :
      HasType env hctx capExpr (.capsule inner) →
      HasType env hctx body retTy →
      isOwnedValueTy retTy = true →
      HasType env hctx (.capsuleLock capExpr body) retTy

/-- Every well-typed expression under `HasType` (excluding non-escaping closure values)
    never produces a dangling borrow or escaping handler capability. -/
theorem well_typed_non_borrow_result
    {env : TyEnv} {hctx : HandlerCtx} {e : Expr} {t : Ty}
    (ht : HasType env hctx e t)
    (hNonEscFn : ∀ ps r, t ≠ Ty.fnTy false ps r) :
    isOwnedValueTy t = true := by
  cases ht with
  | litInt | litBool | litUnit => rfl
  | varOwned _ hown => exact hown
  | projOwned _ hown => exact hown
  | allocStruct _ _ _ => rfl
  | allocEnum _ _ _ => rfl
  | closure _ hret _ =>
    cases ‹Bool› with
    | false => exact False.elim (hNonEscFn _ _ rfl)
    | true => simpa [isOwnedValueTy] using hret
  | deferStmt _ _ hown => exact hown
  | withHandler _ hown => exact hown
  | parallelScope _ _ _ hown => exact hown
  | capsuleLock _ _ hown => exact hown

theorem second_class_borrow_no_escape
    {env : TyEnv} {hctx : HandlerCtx} {e : Expr} {m : PassMode} {inner : Ty}
    (ht : HasType env hctx e (.borrow m inner)) : False := by
  have hown := well_typed_non_borrow_result ht (by intro ps r h; cases h)
  simp [isOwnedValueTy] at hown

theorem single_shot_handler_lexical
    {env : TyEnv} {hctx : HandlerCtx} {tag : Nat} {body : Expr} {t : Ty}
    (ht : HasType env hctx (.withHandler tag body) t) :
    isOwnedValueTy t = true ∧ ∀ htag, t ≠ .handlerCap htag := by
  cases ht with
  | withHandler _ hown =>
    refine ⟨hown, ?_⟩
    intro htag heq
    subst heq
    simp [isOwnedValueTy] at hown

theorem esc_closure_value_only_capture
    {env : TyEnv} {hctx : HandlerCtx} {caps : List CapItem} {body : Expr}
    {ps : List (PassMode × Ty)} {ret : Ty}
    (ht : HasType env hctx (.closure true caps body) (.fnTy true ps ret)) :
    ∀ c ∈ caps, (∀ x, c ≠ .borrowIn x) ∧ (∀ x, c ≠ .borrowInout x) ∧ (∀ k, c ≠ .lexicalHandler k) := by
  cases ht with
  | closure hcap _ _ =>
    intro c hc
    have hsafe : capItemEscapable c = true := hcap c hc
    cases c <;> simp [capItemEscapable] at hsafe ⊢

def isPodScalarTy : Ty → Bool
  | .int | .float64 | .bool | .unit | .id_ _ => true
  | _ => false

structure ReprCStruct where
  fields : List Ty

def isValidReprC (s : ReprCStruct) : Bool :=
  s.fields.all isPodScalarTy

def tyNeedsRc (t : Ty) : Bool :=
  !isPodScalarTy t

def reprCRcOpsList : List Ty → Nat
  | [] => 0
  | t :: rest => (if tyNeedsRc t then 1 else 0) + reprCRcOpsList rest

def reprCRcOps (s : ReprCStruct) : Nat :=
  reprCRcOpsList s.fields

private theorem reprCRcOpsList_zero (fs : List Ty) (h : fs.all isPodScalarTy = true) :
    reprCRcOpsList fs = 0 := by
  induction fs with
  | nil => rfl
  | cons hd tl ih =>
    simp only [List.all_cons, Bool.and_eq_true] at h
    simp [reprCRcOpsList, tyNeedsRc, h.1]
    exact ih h.2

theorem reprC_pod_zero_rc (s : ReprCStruct) (h : isValidReprC s = true) :
    reprCRcOps s = 0 :=
  reprCRcOpsList_zero s.fields h

theorem reprC_pod_fields_owned (s : ReprCStruct) (h : isValidReprC s = true) :
    ∀ t ∈ s.fields, isOwnedValueTy t = true := by
  intro t ht
  unfold isValidReprC at h
  have hpod : isPodScalarTy t = true := List.all_eq_true.mp h t ht
  cases t <;> simp [isPodScalarTy, isOwnedValueTy] at hpod ⊢

end KolvCore
