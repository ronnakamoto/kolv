/-
  KolvCore.Syntax: Core calculus AST and bit-exact 64-bit BufHeader ABI specification
  matching `docs/abi.md` and `runtime/kolv-rt-core/src/header.rs`.
-/

namespace KolvCore

/-- Second-class parameter passing discipline (`in`, `inout`, `take`). -/
inductive PassMode where
  | in_
  | inout
  | take
  deriving DecidableEq, Repr

/-- Reference-counting discipline encoded in bits `[63:62]` of `BufHeader`. -/
inductive RcKind where
  | localNonAtomic
  | sharedAtomic
  | capsuleMutexAtomic
  | staticImmortal
  deriving DecidableEq, Repr

def RcKind.toBits : RcKind → Nat
  | .localNonAtomic     => 0
  | .sharedAtomic       => 1
  | .capsuleMutexAtomic => 2
  | .staticImmortal     => 3

def RcKind.fromBits (n : Nat) : RcKind :=
  match n % 4 with
  | 0 => .localNonAtomic
  | 1 => .sharedAtomic
  | 2 => .capsuleMutexAtomic
  | _ => .staticImmortal

theorem rcKind_bits_roundtrip (k : RcKind) : RcKind.fromBits k.toBits = k := by
  cases k <;> rfl

/-- Bit-exact `BufHeader` constants synchronized with `kolv-rt-core`. -/
def twoPow56 : Nat := 72057594037927936
def twoPow62 : Nat := 4611686018427387904
def rcMax : Nat := twoPow56 - 1
def flagForeign : Nat := 1
def flagCowShared : Nat := 2

def packHeader (k : RcKind) (flags rc : Nat) : Nat :=
  k.toBits * twoPow62 + (flags % 64) * twoPow56 + min rc rcMax

def unpackKind (raw : Nat) : RcKind :=
  RcKind.fromBits (raw / twoPow62)

def unpackFlags (raw : Nat) : Nat :=
  (raw / twoPow56) % 64

def unpackRc (raw : Nat) : Nat :=
  raw % twoPow56

def isImmortal (raw : Nat) : Bool :=
  unpackKind raw == RcKind.staticImmortal

def isUnique (raw : Nat) : Bool :=
  !isImmortal raw && unpackRc raw == 1

def incLocal (raw : Nat) : Nat :=
  if isImmortal raw then raw
  else if unpackRc raw < rcMax then raw + 1
  else raw

def decLocal (raw : Nat) : Bool × Nat :=
  if isImmortal raw then (false, raw)
  else
    let rc := unpackRc raw
    if rc == rcMax then (false, raw)
    else if rc ≤ 1 then (true, raw - rc)
    else (false, raw - 1)

private theorem packHeader_rem_lt (flags rc : Nat) :
    (flags % 64) * twoPow56 + min rc rcMax < twoPow62 := by
  have hf : flags % 64 < 64 := Nat.mod_lt flags (by decide)
  have hr : min rc rcMax < twoPow56 := Nat.lt_of_le_of_lt (Nat.min_le_right _ _) (by decide)
  calc
    (flags % 64) * twoPow56 + min rc rcMax
      < (flags % 64) * twoPow56 + twoPow56 := Nat.add_lt_add_left hr _
    _ = (flags % 64 + 1) * twoPow56 := (Nat.succ_mul (flags % 64) twoPow56).symm
    _ ≤ 64 * twoPow56 := Nat.mul_le_mul_right twoPow56 hf
    _ = twoPow62 := rfl

private theorem packHeader_decomp (k : RcKind) (flags rc : Nat) :
    packHeader k flags rc = min rc rcMax + (k.toBits * 64 + flags % 64) * twoPow56 := by
  unfold packHeader
  have hpow : twoPow62 = 64 * twoPow56 := rfl
  rw [hpow, ← Nat.mul_assoc, ← Nat.add_mul]
  omega

theorem unpackKind_packHeader (k : RcKind) (flags rc : Nat) :
    unpackKind (packHeader k flags rc) = k := by
  unfold unpackKind packHeader
  have hrem := packHeader_rem_lt flags rc
  have hpos : 0 < twoPow62 := by decide
  have heq : k.toBits * twoPow62 + (flags % 64) * twoPow56 + min rc rcMax =
      ((flags % 64) * twoPow56 + min rc rcMax) + k.toBits * twoPow62 := by omega
  rw [heq, Nat.add_mul_div_right _ _ hpos, Nat.div_eq_of_lt hrem, Nat.zero_add]
  exact rcKind_bits_roundtrip k

theorem unpackFlags_packHeader (k : RcKind) (flags rc : Nat) :
    unpackFlags (packHeader k flags rc) = flags % 64 := by
  unfold unpackFlags
  rw [packHeader_decomp]
  have hr : min rc rcMax < twoPow56 := Nat.lt_of_le_of_lt (Nat.min_le_right _ _) (by decide)
  have hf : flags % 64 < 64 := Nat.mod_lt flags (by decide)
  have hpos : 0 < twoPow56 := by decide
  rw [Nat.add_mul_div_right _ _ hpos, Nat.div_eq_of_lt hr, Nat.zero_add,
      Nat.add_comm (k.toBits * 64), Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hf]

theorem unpackRc_packHeader (k : RcKind) (flags rc : Nat) :
    unpackRc (packHeader k flags rc) = min rc rcMax := by
  unfold unpackRc
  rw [packHeader_decomp]
  have hr : min rc rcMax < twoPow56 := Nat.lt_of_le_of_lt (Nat.min_le_right _ _) (by decide)
  rw [Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hr]

private theorem isImmortal_def (raw : Nat) :
    isImmortal raw = (unpackKind raw == RcKind.staticImmortal) := rfl

private theorem isUnique_def (raw : Nat) :
    isUnique raw = (!isImmortal raw && unpackRc raw == 1) := rfl

private theorem incLocal_def (raw : Nat) :
    incLocal raw =
      if isImmortal raw then raw
      else if unpackRc raw < rcMax then raw + 1
      else raw := rfl

private theorem decLocal_def (raw : Nat) :
    decLocal raw =
      if isImmortal raw then (false, raw)
      else
        let rc := unpackRc raw
        if rc == rcMax then (false, raw)
        else if rc ≤ 1 then (true, raw - rc)
        else (false, raw - 1) := rfl

theorem immortal_never_unique (flags rc : Nat) :
    isUnique (packHeader RcKind.staticImmortal flags rc) = false := by
  rw [isUnique_def, isImmortal_def, unpackKind_packHeader]
  have h : (RcKind.staticImmortal == RcKind.staticImmortal) = true := rfl
  rw [h]
  exact Bool.false_and _

theorem immortal_dec_false (flags rc : Nat) :
    (decLocal (packHeader RcKind.staticImmortal flags rc)).1 = false := by
  rw [decLocal_def, isImmortal_def, unpackKind_packHeader]
  have h : (RcKind.staticImmortal == RcKind.staticImmortal) = true := rfl
  rw [h]
  rfl

theorem saturated_inc_stable (k : RcKind) (flags : Nat) :
    incLocal (packHeader k flags rcMax) = packHeader k flags rcMax := by
  rw [incLocal_def, unpackRc_packHeader, Nat.min_self]
  have hlt : ¬ (rcMax < rcMax) := Nat.lt_irrefl rcMax
  simp only [hlt, ↓reduceIte, ite_self]

theorem unique_dec_frees (k : RcKind) (hk : k ≠ RcKind.staticImmortal) (flags : Nat) :
    (decLocal (packHeader k flags 1)).1 = true := by
  rw [decLocal_def, isImmortal_def, unpackKind_packHeader, unpackRc_packHeader]
  have him : (k == RcKind.staticImmortal) = false := beq_false_of_ne hk
  have hle : 1 ≤ rcMax := by unfold rcMax twoPow56; omega
  have hmin : min 1 rcMax = 1 := Nat.min_eq_left hle
  have hlt : 1 < rcMax := by unfold rcMax twoPow56; omega
  have hneq : (1 == rcMax) = false := beq_false_of_ne (Nat.ne_of_lt hlt)
  simp only [him, hmin, hneq, Bool.false_eq_true, ↓reduceIte, Nat.le_refl]

/-- Core types of lambda_Kolv. -/
inductive Ty where
  | int
  | float64
  | bool
  | unit
  | str
  | vec (elem : Ty)
  | structTy (name : String)
  | enumTy (name : String)
  | arena (elem : Ty)
  | id_ (elem : Ty)
  | shared (inner : Ty)
  | capsule (inner : Ty)
  | borrow (mode : PassMode) (inner : Ty)
  | handlerCap (tag : Nat)
  | fnTy (isEsc : Bool) (params : List (PassMode × Ty)) (ret : Ty)

/-- Capture items tracked by System Capless. -/
inductive CapItem where
  | borrowIn (varId : Nat)
  | borrowInout (varId : Nat)
  | ownedVal (varId : Nat)
  | lexicalHandler (tag : Nat)
  deriving DecidableEq, Repr

/-- Single arm inside a Method Bundle (`in`, `inout`, or `take`). -/
structure BundleArm where
  mode : PassMode
  retMode : Option PassMode
  retTy : Ty

/-- Method Bundle definition dispatched strictly by caller access mode. -/
structure BundleDef where
  methodName : String
  arms : List BundleArm

/-- Core calculus expressions. -/
inductive Expr where
  | litInt (n : Int)
  | litBool (b : Bool)
  | litUnit
  | var (id : Nat)
  | proj (base : Expr) (field : Nat) (mutable : Bool)
  | indexProj (base : Expr) (idx : Expr) (mutable : Bool)
  | allocStruct (name : String) (fields : List Expr)
  | allocEnum (name : String) (tag : Nat) (fields : List Expr)
  | matchExpr (scrut : Expr) (arms : List Expr)
  | call (fnId : Nat) (args : List (PassMode × Expr))
  | bundleCall (bundle : String) (mode : PassMode) (recv : Expr) (args : List Expr)
  | closure (isEsc : Bool) (captures : List CapItem) (body : Expr)
  | deferStmt (cleanup : Expr) (body : Expr)
  | withHandler (tag : Nat) (body : Expr)
  | parallelScope (tasks : List Expr)
  | capsuleLock (capExpr : Expr) (body : Expr)
  deriving Repr

end KolvCore
