namespace WeightSpaceHolonomy

structure ZPair where
  p : Nat
  n : Nat

namespace ZPair

def eqv (a b : ZPair) : Prop := a.p + b.n = b.p + a.n
def le  (a b : ZPair) : Prop := a.p + b.n ≤ b.p + a.n

def add (a b : ZPair) : ZPair := ⟨a.p + b.p, a.n + b.n⟩
def neg (a : ZPair) : ZPair := ⟨a.n, a.p⟩
def mul (a b : ZPair) : ZPair :=
  ⟨a.p * b.p + a.n * b.n, a.p * b.n + a.n * b.p⟩
def timesNat (a : ZPair) (k : Nat) : ZPair := ⟨a.p * k, a.n * k⟩

def ofInt : Int → ZPair
  | .ofNat a   => ⟨a, 0⟩
  | .negSucc b => ⟨0, b + 1⟩

def diff : Nat → Nat → Int
  | a, 0         => .ofNat a
  | 0, b+1       => .negSucc b
  | a+1, b+1     => diff a b

def toInt (a : ZPair) : Int := diff a.p a.n

end ZPair

structure RatQ where
  num : ZPair
  predDen : Nat

namespace RatQ

def den (a : RatQ) : Nat := a.predDen + 1

-- (u+1)(v+1) has predecessor uv+u+v.
def prodPred (u v : Nat) : Nat := u * v + u + v

def ofZ (a : ZPair) : RatQ := ⟨a, 0⟩
def frac (a : Int) (predDen : Nat) : RatQ := ⟨ZPair.ofInt a, predDen⟩
def whole (a : Int) : RatQ := frac a 0

def eqv (a b : RatQ) : Prop :=
  ZPair.eqv (a.num.timesNat b.den) (b.num.timesNat a.den)

def le (a b : RatQ) : Prop :=
  ZPair.le (a.num.timesNat b.den) (b.num.timesNat a.den)

def pos (a : RatQ) : Prop := a.num.n < a.num.p

def add (a b : RatQ) : RatQ :=
  ⟨(a.num.timesNat b.den).add (b.num.timesNat a.den),
   prodPred a.predDen b.predDen⟩

def neg (a : RatQ) : RatQ := ⟨a.num.neg, a.predDen⟩
def sub (a b : RatQ) : RatQ := add a (neg b)

def mul (a b : RatQ) : RatQ :=
  ⟨a.num.mul b.num, prodPred a.predDen b.predDen⟩

end RatQ

inductive Ix : Nat → Type where
  | z {n : Nat} : Ix (n+1)
  | s {n : Nat} : Ix n → Ix (n+1)

def ixRank : {n : Nat} → Ix n → Nat
  | _, .z   => 0
  | _, .s i => ixRank i + 1

def sameIx {n : Nat} (i j : Ix n) : Bool :=
  Nat.beq (ixRank i) (ixRank j)

def sumI {α : Type} (zero : α) (add : α → α → α) :
    (n : Nat) → (Ix n → α) → α
  | 0, _   => zero
  | n+1, f => add (f .z) (sumI zero add n (fun i => f (.s i)))

structure Ops (α : Type) where
  zero : α
  one : α
  add : α → α → α
  mul : α → α → α

def zo : Ops ZPair := ⟨⟨0, 0⟩, ⟨1, 0⟩, ZPair.add, ZPair.mul⟩
def qo : Ops RatQ := ⟨RatQ.whole 0, RatQ.whole 1, RatQ.add, RatQ.mul⟩

abbrev Mat (α : Type) (m n : Nat) := Ix m → Ix n → α
abbrev QMat := Mat RatQ
abbrev ZMat := Mat ZPair
abbrev QVec (m : Nat) := QMat m 1
abbrev ZVec (m : Nat) := ZMat m 1

def MatEq {α : Type} {m n : Nat} (R : α → α → Prop)
    (X Y : Mat α m n) : Prop := ∀ i j, R (X i j) (Y i j)

def mm {α : Type} {m k n : Nat} (o : Ops α)
    (X : Mat α m k) (Y : Mat α k n) : Mat α m n :=
  fun i j => sumI o.zero o.add k (fun t => o.mul (X i t) (Y t j))

def tr {α : Type} {m n : Nat} (X : Mat α m n) : Mat α n m :=
  fun i j => X j i

def eye {α : Type} (o : Ops α) (n : Nat) : Mat α n n :=
  fun i j => match sameIx i j with
             | true  => o.one
             | false => o.zero

def Iq (n : Nat) : QMat n n := eye qo n
def Oq (m n : Nat) : QMat m n := fun _ _ => qo.zero
def Oz (m n : Nat) : ZMat m n := fun _ _ => zo.zero

def qeq {m n : Nat} (X Y : QMat m n) : Prop := MatEq RatQ.eqv X Y
def zeq {m n : Nat} (X Y : ZMat m n) : Prop := MatEq ZPair.eqv X Y
def qm {m k n : Nat} (X : QMat m k) (Y : QMat k n) := mm qo X Y
def zm {m k n : Nat} (X : ZMat m k) (Y : ZMat k n) := mm zo X Y

def qa {m n : Nat} (X Y : QMat m n) : QMat m n :=
  fun i j => RatQ.add (X i j) (Y i j)
def qs {m n : Nat} (X Y : QMat m n) : QMat m n :=
  fun i j => RatQ.sub (X i j) (Y i j)
def sc {m n : Nat} (s : RatQ) (X : QMat m n) : QMat m n :=
  fun i j => RatQ.mul s (X i j)
def liftZ {m n : Nat} (X : ZMat m n) : QMat m n :=
  fun i j => RatQ.ofZ (X i j)

local infixl:72 " ⬝ " => qm
local infixl:72 " ⬝ᶻ " => zm
local infixl:65 " +ₘ " => qa
local infixl:65 " -ₘ " => qs
local infix:50 " ≈ₘ " => qeq
local infix:50 " ≈ᵣ " => RatQ.eqv
local infix:50 " ≈ᶻ " => zeq

def frobSq {m n : Nat} (X : QMat m n) : RatQ :=
  sumI qo.zero qo.add m (fun i =>
    sumI qo.zero qo.add n (fun j => RatQ.mul (X i j) (X i j)))

def normSq {n : Nat} (v : QVec n) : RatQ := frobSq v

structure AffineLayer (m n : Nat) where
  W : QMat m n
  b : QVec m

def evalA {m n : Nat} (a : AffineLayer m n) (x : QVec n) : QVec m :=
  (a.W ⬝ x) +ₘ a.b

def Inter {n n' m m' : Nat} (S : QMat n' n) (T : QMat m' m)
    (a : AffineLayer m n) (a' : AffineLayer m' n') : Prop :=
  ((T ⬝ a.W) ≈ₘ (a'.W ⬝ S)) ∧ ((T ⬝ a.b) ≈ₘ a'.b)

def aid (n : Nat) : AffineLayer n n := ⟨Iq n, Oq n 1⟩

def comp {n h m : Nat} (b : AffineLayer m h) (a : AffineLayer h n) :
    AffineLayer m n :=
  ⟨b.W ⬝ a.W, (b.W ⬝ a.b) +ₘ b.b⟩

def edit {m n : Nat} (a e : AffineLayer m n) : AffineLayer m n :=
  ⟨a.W +ₘ e.W, a.b +ₘ e.b⟩

inductive Chain : Nat → Nat → Nat → Type where
  | nil (n : Nat) : Chain 0 n n
  | snoc {l n h m : Nat} :
      Chain l n h → AffineLayer m h → Chain (l+1) n m

def compile : {l n m : Nat} → Chain l n m → AffineLayer m n
  | _, _, _, .nil n    => aid n
  | _, _, _, .snoc c a => comp a (compile c)

def run : {l n m : Nat} → Chain l n m → QVec n → QVec m
  | _, _, _, .nil _, x    => x
  | _, _, _, .snoc c a, x => evalA a (run c x)

inductive Links : {l n n' m m' : Nat} →
    Chain l n m → Chain l n' m' → QMat n' n → QMat m' m → Prop where
  | nil {n n' : Nat} (S : QMat n' n) :
      Links (.nil n) (.nil n') S S
  | snoc {l n n' h h' m m' : Nat}
      {c : Chain l n h} {c' : Chain l n' h'}
      {a : AffineLayer m h} {a' : AffineLayer m' h'}
      {S : QMat n' n} {M : QMat h' h} {T : QMat m' m} :
      Links c c' S M → Inter M T a a' →
      Links (.snoc c a) (.snoc c' a') S T

namespace Lock

def affine_eval : Prop :=
  ∀ {n n' m m' : Nat} (S : QMat n' n) (T : QMat m' m)
    (a : AffineLayer m n) (a' : AffineLayer m' n'),
    Inter S T a a' → ∀ x : QVec n,
      (T ⬝ evalA a x) ≈ₘ evalA a' (S ⬝ x)

def affine_comp : Prop :=
  ∀ {n n' h h' m m' : Nat}
    (S : QMat n' n) (M : QMat h' h) (T : QMat m' m)
    (a : AffineLayer h n) (a' : AffineLayer h' n')
    (b : AffineLayer m h) (b' : AffineLayer m' h'),
    Inter S M a a' → Inter M T b b' →
    Inter S T (comp b a) (comp b' a')

def affine_chain : Prop :=
  ∀ {l n n' m m' : Nat} (c : Chain l n m) (c' : Chain l n' m')
    (S : QMat n' n) (T : QMat m' m),
    Links c c' S T →
    Inter S T (compile c) (compile c') ∧
    (∀ x : QVec n, (T ⬝ run c x) ≈ₘ run c' (S ⬝ x))

def edit_iff : Prop :=
  ∀ {n n' m m' : Nat} (S : QMat n' n) (T : QMat m' m)
    (a e : AffineLayer m n) (a' e' : AffineLayer m' n'),
    Inter S T a a' →
    (Inter S T (edit a e) (edit a' e') ↔
      ((T ⬝ e.W) ≈ₘ (e'.W ⬝ S)) ∧ ((T ⬝ e.b) ≈ₘ e'.b))

end Lock

def compileA {r d : Nat} (A : QMat r d) (P : QMat d d) : QMat r d :=
  A ⬝ (Iq d -ₘ P)

def sumM {K m d : Nat} (F : Ix K → QMat m d) : QMat m d :=
  fun u v => sumI qo.zero qo.add K (fun j => F j u v)

namespace Lock

def lora_span : Prop :=
  ∀ {m r d k : Nat} (W : QMat m d) (B : QMat m r)
    (A : QMat r d) (U : QMat d k),
    (A ⬝ U) ≈ₘ Oq r k →
    (((B ⬝ A) ⬝ U) ≈ₘ Oq m k) ∧
    (∀ (c : QVec k) (x : QVec d), x ≈ₘ (U ⬝ c) →
      ((W +ₘ (B ⬝ A)) ⬝ x) ≈ₘ (W ⬝ x))

def lora_left_inverse : Prop :=
  ∀ {m r d k : Nat} (B : QMat m r) (L : QMat r m)
    (A : QMat r d) (U : QMat d k),
    (L ⬝ B) ≈ₘ Iq r →
    ((((B ⬝ A) ⬝ U) ≈ₘ Oq m k) ↔ ((A ⬝ U) ≈ₘ Oq r k))

def projector_compile : Prop :=
  ∀ {m m' d d' r k : Nat} (A : QMat r d) (P : QMat d d)
    (U : QMat d k) (B : QMat m r)
    (W : QMat m d) (W' : QMat m' d') (S : QMat d' d) (T : QMat m' m),
    (P ⬝ U) ≈ₘ U →
    ((compileA A P ⬝ U) ≈ₘ Oq r k) ∧
    (((B ⬝ compileA A P) ⬝ U) ≈ₘ Oq m k) ∧
    ((((T ⬝ W) ⬝ U) ≈ₘ ((W' ⬝ S) ⬝ U)) →
      ((T ⬝ (W +ₘ (B ⬝ compileA A P))) ⬝ U) ≈ₘ ((W' ⬝ S) ⬝ U))

def multitask : Prop :=
  ∀ {K d m : Nat} (k r : Ix K → Nat)
    (U : (i : Ix K) → QMat d (k i))
    (B : (i : Ix K) → QMat m (r i))
    (A : (i : Ix K) → QMat (r i) (k i)),
    (∀ i, (tr (U i) ⬝ U i) ≈ₘ Iq (k i)) →
    (∀ i j, i ≠ j → (tr (U i) ⬝ U j) ≈ₘ Oq (k i) (k j)) →
    ∀ i, (sumM (fun j => (B j ⬝ A j) ⬝ tr (U j)) ⬝ U i)
      ≈ₘ (B i ⬝ A i)

end Lock

structure QuantMat (m n : Nat) where
  scale : RatQ
  scalePos : RatQ.pos scale
  q : ZMat m n

def dequant {m n : Nat} (Q : QuantMat m n) : QMat m n :=
  sc Q.scale (liftZ Q.q)

def residual {m n : Nat} (W : QMat m n) (Q : QuantMat m n) : QMat m n :=
  W -ₘ dequant Q

def defect {n n' m m' : Nat} (S : QMat n' n) (T : QMat m' m)
    (Q : QuantMat m n) (Q' : QuantMat m' n') : QMat m' n :=
  (T ⬝ dequant Q) -ₘ (dequant Q' ⬝ S)

def Grid4 {m n : Nat} (X : ZMat m n) : Prop :=
  ∀ i j, ZPair.le (ZPair.ofInt (-8)) (X i j) ∧
         ZPair.le (X i j) (ZPair.ofInt 7)

namespace Lock

def residual_iff : Prop :=
  ∀ {n n' m m' : Nat} (W : QMat m n) (W' : QMat m' n')
    (S : QMat n' n) (T : QMat m' m) (Q : QuantMat m n) (Q' : QuantMat m' n'),
    (T ⬝ W) ≈ₘ (W' ⬝ S) →
    (defect S T Q Q' ≈ₘ
      ((residual W' Q' ⬝ S) -ₘ (T ⬝ residual W Q))) ∧
    (((T ⬝ dequant Q) ≈ₘ (dequant Q' ⬝ S)) ↔
      ((T ⬝ residual W Q) ≈ₘ (residual W' Q' ⬝ S)))

def integer_scale : Prop :=
  (∀ {n n' m m' : Nat} (S : ZMat n' n) (T : ZMat m' m)
     (Q : QuantMat m n) (Q' : QuantMat m' n'),
     Q.scale ≈ᵣ Q'.scale →
     (T ⬝ᶻ Q.q) ≈ᶻ (Q'.q ⬝ᶻ S) →
     (((liftZ T ⬝ dequant Q) ≈ₘ (dequant Q' ⬝ liftZ S)) ∧
      (defect (liftZ S) (liftZ T) Q Q' ≈ₘ Oq m' n))) ∧
  (∀ {m n r k : Nat} (Q : QuantMat m n) (B : ZMat m r)
     (A : ZMat r n) (U : QMat n k) (sD : RatQ),
     (liftZ A ⬝ U) ≈ₘ Oq r k →
     ((dequant Q +ₘ sc sD (liftZ (B ⬝ᶻ A))) ⬝ U) ≈ₘ (dequant Q ⬝ U))

def frobenius_bound : Prop :=
  ∀ {n n' m m' : Nat} (W : QMat m n) (W' : QMat m' n')
    (S : QMat n' n) (T : QMat m' m) (Q : QuantMat m n) (Q' : QuantMat m' n'),
    (T ⬝ W) ≈ₘ (W' ⬝ S) →
    (tr T ⬝ T) ≈ₘ Iq m →
    (S ⬝ tr S) ≈ₘ Iq n' →
    RatQ.le (frobSq (defect S T Q Q'))
      (RatQ.add (RatQ.mul (RatQ.whole 2) (frobSq (residual W Q)))
                (RatQ.mul (RatQ.whole 2) (frobSq (residual W' Q'))))

end Lock

def roundErr {d h : Nat} (D : QMat d h) (H : QuantMat h d)
    (v : ZVec d) : QVec d :=
  ((D ⬝ dequant H) -ₘ Iq d) ⬝ liftZ v

namespace Lock

def bottleneck : Prop :=
  ∀ {d h : Nat} (H : QuantMat h d) (D : QMat d h) (v : ZVec d),
    (¬ (v ≈ᶻ Oz d 1)) →
    (H.q ⬝ᶻ v) ≈ᶻ Oz h 1 →
    (normSq (roundErr D H v) ≈ᵣ normSq (liftZ v)) ∧
    RatQ.pos (normSq (liftZ v))

end Lock

namespace FourBit

def emptyI {α : Type} (i : Ix 0) : α := nomatch i

def consAux {α : Type} : {m : Nat} → Ix m →
    (match m with | 0 => PUnit | k + 1 => α → (Ix k → α) → α)
  | _, .z   => fun a _ => a
  | _, .s i => fun _ f => f i

def consI {α : Type} {n : Nat} (a : α) (f : Ix n → α) (i : Ix (n+1)) : α :=
  consAux i a f

def row1 {α : Type} (a : α) : Ix 1 → α := consI a emptyI
def row2 {α : Type} (a b : α) : Ix 2 → α := consI a (row1 b)
def row4 {α : Type} (a b c d : α) : Ix 4 → α :=
  consI a (consI b (row2 c d))

def codes {m n : Nat} (X : Mat Int m n) : ZMat m n :=
  fun i j => ZPair.ofInt (X i j)

def W : ZMat 2 4 := codes (row2
  (row4 1 2 (-1) 3)
  (row4 (-2) 1 2 (-1)))

def Wp : ZMat 2 4 := codes (row2
  (row4 (-2) 1 2 (-1))
  (row4 (-1) 3 1 2))

def A : ZMat 1 4 := codes (row1 (row4 1 (-1) 2 (-2)))
def B : ZMat 2 1 := codes (row2 (row1 2) (row1 (-1)))

def Ap : ZMat 1 4 := codes (row1 (row4 2 (-2) 1 (-1)))
def Bp : ZMat 2 1 := codes (row2 (row1 1) (row1 2))

def S : ZMat 4 4 := codes (row4
  (row4 0 0 1 0) (row4 0 0 0 1)
  (row4 1 0 0 0) (row4 0 1 0 0))

def T : ZMat 2 2 := codes (row2 (row2 0 (-1)) (row2 1 0))

def U : ZMat 4 2 := codes (row4
  (row2 1 0) (row2 1 0) (row2 0 1) (row2 0 1))

def V : ZMat 4 2 := codes (row4
  (row2 1 0) (row2 (-1) 0) (row2 0 1) (row2 0 (-1)))

def dW  : ZMat 2 4 := B ⬝ᶻ A
def dWp : ZMat 2 4 := Bp ⬝ᶻ Ap
def enc : ZMat 2 4 := tr U
def v : ZVec 4 := tr A

-- Unit numerator, denominator p+1. Positivity holds by reflexivity.
def pack {m n : Nat} (p : Nat) (X : ZMat m n) : QuantMat m n :=
  ⟨RatQ.frac 1 p, Nat.le.refl, X⟩

def base   := pack 1 W
def baseP  := pack 1 Wp
def delta  := pack 3 dW
def deltaP := pack 3 dWp
def hub    := pack 1 enc
def dec : QMat 4 2 := liftZ U

def codesOK : Prop :=
  Grid4 W ∧ Grid4 Wp ∧ Grid4 A ∧ Grid4 B ∧ Grid4 Ap ∧ Grid4 Bp ∧
  Grid4 dW ∧ Grid4 dWp ∧ Grid4 enc ∧ Grid4 U ∧ Grid4 V ∧
  Grid4 S ∧ Grid4 T ∧ Grid4 v

end FourBit

namespace Lock

open FourBit

def witness4 : Prop :=
  codesOK ∧
  ((tr (liftZ U) ⬝ liftZ V) ≈ₘ Oq 2 2) ∧
  ((tr (liftZ U) ⬝ liftZ U) ≈ₘ sc (RatQ.whole 2) (Iq 2)) ∧
  ((tr (liftZ V) ⬝ liftZ V) ≈ₘ sc (RatQ.whole 2) (Iq 2)) ∧
  ((dequant delta ⬝ liftZ U) ≈ₘ Oq 2 2) ∧
  (frobSq (dequant delta ⬝ liftZ V) ≈ᵣ RatQ.frac 25 3) ∧
  RatQ.pos (frobSq (dequant delta ⬝ liftZ V)) ∧
  ((liftZ T ⬝ (dequant base +ₘ dequant delta)) ≈ₘ
    ((dequant baseP +ₘ dequant deltaP) ⬝ liftZ S)) ∧
  ((dequant hub ⬝ dec) ≈ₘ Iq 2) ∧
  ((enc ⬝ᶻ v) ≈ᶻ Oz 2 1) ∧
  (normSq (roundErr dec hub v) ≈ᵣ RatQ.whole 10) ∧
  RatQ.pos (normSq (roundErr dec hub v))

end Lock


theorem nMulAdd (a b c : Nat) : a*(b+c) = a*b+a*c := by
  induction c with
  | zero => rfl
  | succ c ih =>
      rw [Nat.add_succ, Nat.mul_succ, Nat.mul_succ, ih, Nat.add_assoc]

theorem nMulAssoc (a b c : Nat) : a*b*c = a*(b*c) := by
  induction c with
  | zero => rfl
  | succ c ih =>
      rw [Nat.mul_succ, Nat.mul_succ, nMulAdd, ih]

theorem nMulLeftComm (a b c : Nat) : a*(b*c) = b*(a*c) := by
  rw [← nMulAssoc a b c, Nat.mul_comm a b, nMulAssoc b a c]

theorem nAddSwap (a b c d : Nat) : (a+b)+(c+d) = (a+c)+(b+d) := by
  rw [Nat.add_assoc, Nat.add_assoc, Nat.add_left_comm b c d]

theorem nAddMul (a b c : Nat) : (a+b)*c = a*c+b*c := by
  induction c with
  | zero => rfl
  | succ c ih =>
      rw [Nat.mul_succ, Nat.mul_succ, Nat.mul_succ, ih, nAddSwap]


inductive NExpr where
  | zero : NExpr
  | one : NExpr
  | var (v : Nat) : NExpr
  | add (a b : NExpr) : NExpr
  | mul (a b : NExpr) : NExpr

def neval (env : Nat → Nat) : NExpr → Nat
  | .zero => 0
  | .one => 1
  | .var v => env v
  | .add a b => neval env a + neval env b
  | .mul a b => neval env a * neval env b

abbrev MMon := List Nat

def meval (env : Nat → Nat) : MMon → Nat
  | [] => 1
  | v::vs => env v * meval env vs

abbrev MPoly := List MMon

def peval (env : Nat → Nat) : MPoly → Nat
  | [] => 0
  | m::ms => meval env m + peval env ms

def insertMon (v : Nat) : MMon → MMon
  | [] => [v]
  | w::ws =>
      match Nat.blt v w with
      | true => v::w::ws
      | false => w::insertMon v ws

def sortMon : MMon → MMon
  | [] => []
  | v::vs => insertMon v (sortMon vs)

theorem monInsertEval (env : Nat → Nat) (v : Nat) (m : MMon) :
    meval env (insertMon v m) = env v * meval env m := by
  induction m with
  | nil => rfl
  | cons w ws ih =>
      cases h : Nat.blt v w
      · dsimp only [insertMon]
        rw [h]
        dsimp only
        rw [meval, ih, meval, nMulLeftComm]
      · dsimp only [insertMon]
        rw [h]
        rfl

theorem monSortEval (env : Nat → Nat) (m : MMon) :
    meval env (sortMon m) = meval env m := by
  induction m with
  | nil => rfl
  | cons v vs ih =>
      rw [sortMon, monInsertEval, ih]
      rfl


def monLt : MMon → MMon → Bool
  | [], [] => false
  | [], _::_ => true
  | _::_, [] => false
  | a::as, b::bs =>
      match Nat.beq a b with
      | true => monLt as bs
      | false => Nat.blt a b

def insertPoly (m : MMon) : MPoly → MPoly
  | [] => [m]
  | x::xs =>
      match monLt m x with
      | true => m::x::xs
      | false => x::insertPoly m xs

def sortPoly : MPoly → MPoly
  | [] => []
  | m::ms => insertPoly m (sortPoly ms)

theorem polyInsertEval (env : Nat → Nat) (m : MMon) (p : MPoly) :
    peval env (insertPoly m p) = meval env m + peval env p := by
  induction p with
  | nil => rfl
  | cons x xs ih =>
      cases h : monLt m x
      · dsimp only [insertPoly]
        rw [h]
        dsimp only
        rw [peval, ih, peval, Nat.add_left_comm]
      · dsimp only [insertPoly]
        rw [h]
        rfl

theorem polySortEval (env : Nat → Nat) (p : MPoly) :
    peval env (sortPoly p) = peval env p := by
  induction p with
  | nil => rfl
  | cons m ms ih =>
      rw [sortPoly, polyInsertEval, ih]
      rfl

theorem polyAppendEval (env : Nat → Nat) (p q : MPoly) :
    peval env (p ++ q) = peval env p + peval env q := by
  induction p with
  | nil =>
      dsimp only [peval]
      rw [Nat.zero_add]
      rfl
  | cons m ms ih =>
      rw [List.cons_append, peval, ih, peval, Nat.add_assoc]


theorem monAppendEval (env : Nat → Nat) (m₁ m₂ : MMon) :
    meval env (m₁ ++ m₂) = meval env m₁ * meval env m₂ := by
  induction m₁ with
  | nil =>
      dsimp only [meval]
      rw [Nat.one_mul]
      rfl
  | cons v vs ih =>
      rw [List.cons_append, meval, ih, meval, nMulAssoc]

def mulMonPoly (m : MMon) : MPoly → MPoly
  | [] => []
  | q::qs => (m ++ q)::mulMonPoly m qs

def mulPoly : MPoly → MPoly → MPoly
  | [], _ => []
  | m::ms, qs => mulMonPoly m qs ++ mulPoly ms qs

theorem mulMonPolyEval (env : Nat → Nat) (m : MMon) (p : MPoly) :
    peval env (mulMonPoly m p) = meval env m * peval env p := by
  induction p with
  | nil => rfl
  | cons q qs ih =>
      rw [mulMonPoly, peval, monAppendEval, ih, peval, nMulAdd]

theorem mulPolyEval (env : Nat → Nat) (p q : MPoly) :
    peval env (mulPoly p q) = peval env p * peval env q := by
  induction p with
  | nil =>
      dsimp only [mulPoly, peval]
      rw [Nat.zero_mul]
  | cons m ms ih =>
      rw [mulPoly, polyAppendEval, mulMonPolyEval, ih, peval, nAddMul]

def nexpand : NExpr → MPoly
  | .zero => []
  | .one => [[]]
  | .var v => [[v]]
  | .add a b => nexpand a ++ nexpand b
  | .mul a b => mulPoly (nexpand a) (nexpand b)

theorem expandEval (env : Nat → Nat) (e : NExpr) :
    peval env (nexpand e) = neval env e := by
  induction e with
  | zero => rfl
  | one => rfl
  | var v =>
      dsimp only [nexpand, peval, meval]
      rw [Nat.mul_one, Nat.add_zero]
      rfl
  | add a b iha ihb =>
      rw [nexpand, polyAppendEval, iha, ihb]
      rfl
  | mul a b iha ihb =>
      rw [nexpand, mulPolyEval, iha, ihb]
      rfl

def sortMonPoly : MPoly → MPoly
  | [] => []
  | m::ms => sortMon m::sortMonPoly ms

theorem sortMonPolyEval (env : Nat → Nat) (p : MPoly) :
    peval env (sortMonPoly p) = peval env p := by
  induction p with
  | nil => rfl
  | cons m ms ih =>
      rw [sortMonPoly, peval, monSortEval, ih]
      rfl

def normPoly (p : MPoly) : MPoly := sortPoly (sortMonPoly p)
def normExpr (e : NExpr) : MPoly := normPoly (nexpand e)

theorem normExprEval (env : Nat → Nat) (e : NExpr) :
    peval env (normExpr e) = neval env e := by
  rw [normExpr, normPoly, polySortEval, sortMonPolyEval, expandEval]

theorem nexprEqOfNorm (env : Nat → Nat) (a b : NExpr)
    (h : normExpr a = normExpr b) : neval env a = neval env b := by
  rw [← normExprEval env a, ← normExprEval env b, h]


theorem qRefl (a : RatQ) : a ≈ᵣ a := by
  exact rfl

theorem qSymm {a b : RatQ} (h : a ≈ᵣ b) : b ≈ᵣ a := by
  exact Eq.symm h

theorem qAddComm (a b : RatQ) : (a.add b) ≈ᵣ (b.add a) := by
  dsimp only [RatQ.eqv,ZPair.eqv,RatQ.sub,RatQ.add,RatQ.mul,RatQ.neg,ZPair.add,ZPair.neg,ZPair.mul,ZPair.timesNat,RatQ.whole,RatQ.frac,ZPair.ofInt,RatQ.den,RatQ.prodPred]
  exact nexprEqOfNorm (fun
    | 0 => a.num.p
    | 1 => b.predDen
    | 2 => b.num.p
    | 3 => a.predDen
    | 4 => b.num.n
    | 5 => a.num.n
    | _ => 0)
    (.add (.mul (.add (.mul (.var 0) (.add (.var 1) .one)) (.mul (.var 2) (.add (.var 3) .one))) (.add (.add (.add (.mul (.var 1) (.var 3)) (.var 1)) (.var 3)) .one)) (.mul (.add (.mul (.var 4) (.add (.var 3) .one)) (.mul (.var 5) (.add (.var 1) .one))) (.add (.add (.add (.mul (.var 3) (.var 1)) (.var 3)) (.var 1)) .one)))
    (.add (.mul (.add (.mul (.var 2) (.add (.var 3) .one)) (.mul (.var 0) (.add (.var 1) .one))) (.add (.add (.add (.mul (.var 3) (.var 1)) (.var 3)) (.var 1)) .one)) (.mul (.add (.mul (.var 5) (.add (.var 1) .one)) (.mul (.var 4) (.add (.var 3) .one))) (.add (.add (.add (.mul (.var 1) (.var 3)) (.var 1)) (.var 3)) .one))) rfl

theorem qAddZero (a : RatQ) : (a.add (RatQ.whole 0)) ≈ᵣ a := by
  dsimp only [RatQ.eqv,ZPair.eqv,RatQ.sub,RatQ.add,RatQ.mul,RatQ.neg,ZPair.add,ZPair.neg,ZPair.mul,ZPair.timesNat,RatQ.whole,RatQ.frac,ZPair.ofInt,RatQ.den,RatQ.prodPred]
  exact nexprEqOfNorm (fun
    | 0 => a.num.p
    | 1 => a.predDen
    | 2 => a.num.n
    | _ => 0)
    (.add (.mul (.add (.mul (.var 0) (.add .zero .one)) (.mul .zero (.add (.var 1) .one))) (.add (.var 1) .one)) (.mul (.var 2) (.add (.add (.add (.mul (.var 1) .zero) (.var 1)) .zero) .one)))
    (.add (.mul (.var 0) (.add (.add (.add (.mul (.var 1) .zero) (.var 1)) .zero) .one)) (.mul (.add (.mul (.var 2) (.add .zero .one)) (.mul .zero (.add (.var 1) .one))) (.add (.var 1) .one))) rfl

theorem qAddNeg (a : RatQ) : (a.add a.neg) ≈ᵣ RatQ.whole 0 := by
  dsimp only [RatQ.eqv,ZPair.eqv,RatQ.sub,RatQ.add,RatQ.mul,RatQ.neg,ZPair.add,ZPair.neg,ZPair.mul,ZPair.timesNat,RatQ.whole,RatQ.frac,ZPair.ofInt,RatQ.den,RatQ.prodPred]
  exact nexprEqOfNorm (fun
    | 0 => a.num.p
    | 1 => a.predDen
    | 2 => a.num.n
    | _ => 0)
    (.add (.mul (.add (.mul (.var 0) (.add (.var 1) .one)) (.mul (.var 2) (.add (.var 1) .one))) (.add .zero .one)) (.mul .zero (.add (.add (.add (.mul (.var 1) (.var 1)) (.var 1)) (.var 1)) .one)))
    (.add (.mul .zero (.add (.add (.add (.mul (.var 1) (.var 1)) (.var 1)) (.var 1)) .one)) (.mul (.add (.mul (.var 2) (.add (.var 1) .one)) (.mul (.var 0) (.add (.var 1) .one))) (.add .zero .one))) rfl

theorem qMulAssoc (a b c : RatQ) : ((a.mul b).mul c) ≈ᵣ (a.mul (b.mul c)) := by
  dsimp only [RatQ.eqv,ZPair.eqv,RatQ.sub,RatQ.add,RatQ.mul,RatQ.neg,ZPair.add,ZPair.neg,ZPair.mul,ZPair.timesNat,RatQ.whole,RatQ.frac,ZPair.ofInt,RatQ.den,RatQ.prodPred]
  exact nexprEqOfNorm (fun
    | 0 => a.num.p
    | 1 => b.num.p
    | 2 => a.num.n
    | 3 => b.num.n
    | 4 => c.num.p
    | 5 => c.num.n
    | 6 => a.predDen
    | 7 => b.predDen
    | 8 => c.predDen
    | _ => 0)
    (.add (.mul (.add (.mul (.add (.mul (.var 0) (.var 1)) (.mul (.var 2) (.var 3))) (.var 4)) (.mul (.add (.mul (.var 0) (.var 3)) (.mul (.var 2) (.var 1))) (.var 5))) (.add (.add (.add (.mul (.var 6) (.add (.add (.mul (.var 7) (.var 8)) (.var 7)) (.var 8))) (.var 6)) (.add (.add (.mul (.var 7) (.var 8)) (.var 7)) (.var 8))) .one)) (.mul (.add (.mul (.var 0) (.add (.mul (.var 1) (.var 5)) (.mul (.var 3) (.var 4)))) (.mul (.var 2) (.add (.mul (.var 1) (.var 4)) (.mul (.var 3) (.var 5))))) (.add (.add (.add (.mul (.add (.add (.mul (.var 6) (.var 7)) (.var 6)) (.var 7)) (.var 8)) (.add (.add (.mul (.var 6) (.var 7)) (.var 6)) (.var 7))) (.var 8)) .one)))
    (.add (.mul (.add (.mul (.var 0) (.add (.mul (.var 1) (.var 4)) (.mul (.var 3) (.var 5)))) (.mul (.var 2) (.add (.mul (.var 1) (.var 5)) (.mul (.var 3) (.var 4))))) (.add (.add (.add (.mul (.add (.add (.mul (.var 6) (.var 7)) (.var 6)) (.var 7)) (.var 8)) (.add (.add (.mul (.var 6) (.var 7)) (.var 6)) (.var 7))) (.var 8)) .one)) (.mul (.add (.mul (.add (.mul (.var 0) (.var 1)) (.mul (.var 2) (.var 3))) (.var 5)) (.mul (.add (.mul (.var 0) (.var 3)) (.mul (.var 2) (.var 1))) (.var 4))) (.add (.add (.add (.mul (.var 6) (.add (.add (.mul (.var 7) (.var 8)) (.var 7)) (.var 8))) (.var 6)) (.add (.add (.mul (.var 7) (.var 8)) (.var 7)) (.var 8))) .one))) rfl

theorem qMulComm (a b : RatQ) : (a.mul b) ≈ᵣ (b.mul a) := by
  dsimp only [RatQ.eqv,ZPair.eqv,RatQ.sub,RatQ.add,RatQ.mul,RatQ.neg,ZPair.add,ZPair.neg,ZPair.mul,ZPair.timesNat,RatQ.whole,RatQ.frac,ZPair.ofInt,RatQ.den,RatQ.prodPred]
  exact nexprEqOfNorm (fun
    | 0 => a.num.p
    | 1 => b.num.p
    | 2 => a.num.n
    | 3 => b.num.n
    | 4 => b.predDen
    | 5 => a.predDen
    | _ => 0)
    (.add (.mul (.add (.mul (.var 0) (.var 1)) (.mul (.var 2) (.var 3))) (.add (.add (.add (.mul (.var 4) (.var 5)) (.var 4)) (.var 5)) .one)) (.mul (.add (.mul (.var 1) (.var 2)) (.mul (.var 3) (.var 0))) (.add (.add (.add (.mul (.var 5) (.var 4)) (.var 5)) (.var 4)) .one)))
    (.add (.mul (.add (.mul (.var 1) (.var 0)) (.mul (.var 3) (.var 2))) (.add (.add (.add (.mul (.var 5) (.var 4)) (.var 5)) (.var 4)) .one)) (.mul (.add (.mul (.var 0) (.var 3)) (.mul (.var 2) (.var 1))) (.add (.add (.add (.mul (.var 4) (.var 5)) (.var 4)) (.var 5)) .one))) rfl

theorem qMulOne (a : RatQ) : (a.mul (RatQ.whole 1)) ≈ᵣ a := by
  dsimp only [RatQ.eqv,ZPair.eqv,RatQ.sub,RatQ.add,RatQ.mul,RatQ.neg,ZPair.add,ZPair.neg,ZPair.mul,ZPair.timesNat,RatQ.whole,RatQ.frac,ZPair.ofInt,RatQ.den,RatQ.prodPred]
  exact nexprEqOfNorm (fun
    | 0 => a.num.p
    | 1 => a.num.n
    | 2 => a.predDen
    | _ => 0)
    (.add (.mul (.add (.mul (.var 0) .one) (.mul (.var 1) .zero)) (.add (.var 2) .one)) (.mul (.var 1) (.add (.add (.add (.mul (.var 2) .zero) (.var 2)) .zero) .one)))
    (.add (.mul (.var 0) (.add (.add (.add (.mul (.var 2) .zero) (.var 2)) .zero) .one)) (.mul (.add (.mul (.var 0) .zero) (.mul (.var 1) .one)) (.add (.var 2) .one))) rfl

theorem qMulZero (a : RatQ) : (a.mul (RatQ.whole 0)) ≈ᵣ RatQ.whole 0 := by
  dsimp only [RatQ.eqv,ZPair.eqv,RatQ.sub,RatQ.add,RatQ.mul,RatQ.neg,ZPair.add,ZPair.neg,ZPair.mul,ZPair.timesNat,RatQ.whole,RatQ.frac,ZPair.ofInt,RatQ.den,RatQ.prodPred]
  exact nexprEqOfNorm (fun
    | 0 => a.num.p
    | 1 => a.num.n
    | 2 => a.predDen
    | _ => 0)
    (.add (.mul (.add (.mul (.var 0) .zero) (.mul (.var 1) .zero)) (.add .zero .one)) (.mul .zero (.add (.add (.add (.mul (.var 2) .zero) (.var 2)) .zero) .one)))
    (.add (.mul .zero (.add (.add (.add (.mul (.var 2) .zero) (.var 2)) .zero) .one)) (.mul (.add (.mul (.var 0) .zero) (.mul (.var 1) .zero)) (.add .zero .one))) rfl

theorem qNegMul (a b : RatQ) : ((a.neg).mul b) ≈ᵣ ((a.mul b).neg) := by
  dsimp only [RatQ.eqv,ZPair.eqv,RatQ.sub,RatQ.add,RatQ.mul,RatQ.neg,ZPair.add,ZPair.neg,ZPair.mul,ZPair.timesNat,RatQ.whole,RatQ.frac,ZPair.ofInt,RatQ.den,RatQ.prodPred]
  exact nexprEqOfNorm (fun
    | 0 => a.num.n
    | 1 => b.num.p
    | 2 => a.num.p
    | 3 => b.num.n
    | 4 => a.predDen
    | 5 => b.predDen
    | _ => 0)
    (.add (.mul (.add (.mul (.var 0) (.var 1)) (.mul (.var 2) (.var 3))) (.add (.add (.add (.mul (.var 4) (.var 5)) (.var 4)) (.var 5)) .one)) (.mul (.add (.mul (.var 2) (.var 1)) (.mul (.var 0) (.var 3))) (.add (.add (.add (.mul (.var 4) (.var 5)) (.var 4)) (.var 5)) .one)))
    (.add (.mul (.add (.mul (.var 2) (.var 3)) (.mul (.var 0) (.var 1))) (.add (.add (.add (.mul (.var 4) (.var 5)) (.var 4)) (.var 5)) .one)) (.mul (.add (.mul (.var 0) (.var 3)) (.mul (.var 2) (.var 1))) (.add (.add (.add (.mul (.var 4) (.var 5)) (.var 4)) (.var 5)) .one))) rfl

theorem qNegAdd (a b : RatQ) : ((a.add b).neg) ≈ᵣ ((a.neg).add (b.neg)) := by
  dsimp only [RatQ.eqv,ZPair.eqv,RatQ.sub,RatQ.add,RatQ.mul,RatQ.neg,ZPair.add,ZPair.neg,ZPair.mul,ZPair.timesNat,RatQ.whole,RatQ.frac,ZPair.ofInt,RatQ.den,RatQ.prodPred]

theorem qNegNeg (a : RatQ) : ((a.neg).neg) ≈ᵣ a := by
  dsimp only [RatQ.eqv,ZPair.eqv,RatQ.sub,RatQ.add,RatQ.mul,RatQ.neg,ZPair.add,ZPair.neg,ZPair.mul,ZPair.timesNat,RatQ.whole,RatQ.frac,ZPair.ofInt,RatQ.den,RatQ.prodPred]

theorem denProd (u v : Nat) : RatQ.prodPred u v + 1 = (u+1)*(v+1) := by
  dsimp only [RatQ.prodPred]
  exact nexprEqOfNorm (fun
    | 0 => u
    | 1 => v
    | _ => 0)
    (.add (.add (.add (.mul (.var 0) (.var 1)) (.var 0)) (.var 1)) .one)
    (.mul (.add (.var 0) .one) (.add (.var 1) .one)) rfl


theorem zLiftCong {a b : ZPair} (h : ZPair.eqv a b) :
    RatQ.ofZ a ≈ᵣ RatQ.ofZ b := by
  dsimp only [RatQ.eqv,ZPair.eqv,RatQ.ofZ,ZPair.timesNat,RatQ.den]
  rw [Nat.mul_one, Nat.mul_one, Nat.mul_one, Nat.mul_one]
  exact h

theorem zLiftAdd (a b : ZPair) : RatQ.ofZ (a.add b) ≈ᵣ ((RatQ.ofZ a).add (RatQ.ofZ b)) := by
  dsimp only [RatQ.eqv,ZPair.eqv,RatQ.ofZ,RatQ.add,RatQ.mul,ZPair.add,ZPair.mul,ZPair.timesNat,RatQ.den,RatQ.prodPred]
  exact nexprEqOfNorm (fun
    | 0 => a.p
    | 1 => b.p
    | 2 => a.n
    | 3 => b.n
    | _ => 0)
    (.add (.mul (.add (.var 0) (.var 1)) (.add (.add (.add (.mul .zero .zero) .zero) .zero) .one)) (.mul (.add (.mul (.var 2) (.add .zero .one)) (.mul (.var 3) (.add .zero .one))) (.add .zero .one)))
    (.add (.mul (.add (.mul (.var 0) (.add .zero .one)) (.mul (.var 1) (.add .zero .one))) (.add .zero .one)) (.mul (.add (.var 2) (.var 3)) (.add (.add (.add (.mul .zero .zero) .zero) .zero) .one))) rfl

theorem zLiftMul (a b : ZPair) : RatQ.ofZ (a.mul b) ≈ᵣ ((RatQ.ofZ a).mul (RatQ.ofZ b)) := by
  dsimp only [RatQ.eqv,ZPair.eqv,RatQ.ofZ,RatQ.add,RatQ.mul,ZPair.add,ZPair.mul,ZPair.timesNat,RatQ.den,RatQ.prodPred]


theorem denAdd (a b : RatQ) : (a.add b).den = a.den*b.den := by
  exact denProd a.predDen b.predDen

theorem denMul (a b : RatQ) : (a.mul b).den = a.den*b.den := by
  exact denProd a.predDen b.predDen

theorem denNeg (a : RatQ) : (a.neg).den = a.den := by
  exact rfl

theorem qNegCong {a b : RatQ} (h : a ≈ᵣ b) : a.neg ≈ᵣ b.neg := by
  dsimp only [RatQ.eqv,ZPair.eqv,RatQ.neg,ZPair.neg,ZPair.timesNat,RatQ.den] at h ⊢
  rw [Nat.add_comm (a.num.n * (b.predDen + 1)) (b.num.p * (a.predDen + 1))]
  rw [Nat.add_comm (b.num.n * (a.predDen + 1)) (a.num.p * (b.predDen + 1))]
  exact Eq.symm h



def qNN (a : RatQ) : Prop := a.num.n ≤ a.num.p

theorem nSquareNN (p n : Nat) : p*n+n*p ≤ p*p+n*n := by
  cases Nat.le_total n p with
  | inl h =>
      cases Nat.le.dest h with
      | intro k hk =>
          apply Nat.le.intro (k := k*k)
          rw [← hk]
          exact nexprEqOfNorm (fun
            | 0 => n
            | 1 => k
            | _ => 0)
            (.add (.add (.mul (.add (.var 0) (.var 1)) (.var 0)) (.mul (.var 0) (.add (.var 0) (.var 1)))) (.mul (.var 1) (.var 1)))
            (.add (.mul (.add (.var 0) (.var 1)) (.add (.var 0) (.var 1))) (.mul (.var 0) (.var 0))) rfl
  | inr h =>
      cases Nat.le.dest h with
      | intro k hk =>
          apply Nat.le.intro (k := k*k)
          rw [← hk]
          exact nexprEqOfNorm (fun
            | 0 => p
            | 1 => k
            | _ => 0)
            (.add (.add (.mul (.var 0) (.add (.var 0) (.var 1))) (.mul (.add (.var 0) (.var 1)) (.var 0))) (.mul (.var 1) (.var 1)))
            (.add (.mul (.var 0) (.var 0)) (.mul (.add (.var 0) (.var 1)) (.add (.var 0) (.var 1)))) rfl

theorem qSquareNN (a : RatQ) : qNN (a.mul a) := by
  dsimp only [qNN,RatQ.mul,ZPair.mul]
  exact nSquareNN a.num.p a.num.n


theorem nSquarePos (p n : Nat) (hne : n ≠ p) : p*n+n*p < p*p+n*n := by
  cases Nat.le_total n p with
  | inl h =>
      cases Nat.le.dest h with
      | intro k hk =>
          cases k with
          | zero =>
              exact False.elim (hne hk)
          | succ k =>
              apply Nat.le.intro (k := k*k + (k+k))
              rw [← hk]
              exact nexprEqOfNorm (fun
                | 0 => n
                | 1 => k
                | _ => 0)
                (.add (.add (.add (.mul (.add (.var 0) (.add (.var 1) .one)) (.var 0)) (.mul (.var 0) (.add (.var 0) (.add (.var 1) .one)))) .one) (.add (.mul (.var 1) (.var 1)) (.add (.var 1) (.var 1))))
                (.add (.mul (.add (.var 0) (.add (.var 1) .one)) (.add (.var 0) (.add (.var 1) .one))) (.mul (.var 0) (.var 0))) rfl
  | inr h =>
      cases Nat.le.dest h with
      | intro k hk =>
          cases k with
          | zero =>
              exact False.elim (hne (Eq.symm hk))
          | succ k =>
              apply Nat.le.intro (k := k*k + (k+k))
              rw [← hk]
              exact nexprEqOfNorm (fun
                | 0 => p
                | 1 => k
                | _ => 0)
                (.add (.add (.add (.mul (.var 0) (.add (.var 0) (.add (.var 1) .one))) (.mul (.add (.var 0) (.add (.var 1) .one)) (.var 0))) .one) (.add (.mul (.var 1) (.var 1)) (.add (.var 1) (.var 1))))
                (.add (.mul (.var 0) (.var 0)) (.mul (.add (.var 0) (.add (.var 1) .one)) (.add (.var 0) (.add (.var 1) .one)))) rfl

theorem qSquarePos {a : RatQ} (h : a.num.n ≠ a.num.p) : RatQ.pos (a.mul a) := by
  dsimp only [RatQ.pos,RatQ.mul,ZPair.mul]
  exact nSquarePos a.num.p a.num.n h


theorem qNNAdd {a b : RatQ} (ha : qNN a) (hb : qNN b) : qNN (a.add b) := by
  dsimp only [qNN,RatQ.add,ZPair.add,ZPair.timesNat]
  exact Nat.add_le_add
    (Nat.mul_le_mul_right b.den ha)
    (Nat.mul_le_mul_right a.den hb)

theorem qPosAddNN {a b : RatQ} (ha : RatQ.pos a) (hb : qNN b) : RatQ.pos (a.add b) := by
  dsimp only [RatQ.pos,qNN,RatQ.add,ZPair.add,ZPair.timesNat,RatQ.den] at ha hb ⊢
  exact Nat.add_lt_add_of_lt_of_le
    (Nat.mul_lt_mul_of_pos_right ha (Nat.succ_pos b.predDen))
    (Nat.mul_le_mul_right (a.predDen + 1) hb)

theorem qNNAddPos {a b : RatQ} (ha : qNN a) (hb : RatQ.pos b) : RatQ.pos (a.add b) := by
  dsimp only [RatQ.pos,qNN,RatQ.add,ZPair.add,ZPair.timesNat,RatQ.den] at ha hb ⊢
  exact Nat.add_lt_add_of_le_of_lt
    (Nat.mul_le_mul_right (b.predDen + 1) ha)
    (Nat.mul_lt_mul_of_pos_right hb (Nat.succ_pos a.predDen))


theorem qLEofDiff {x y : RatQ} (h : qNN (y.sub x)) : RatQ.le x y := by
  dsimp only [qNN,RatQ.le,RatQ.sub,RatQ.add,RatQ.neg,ZPair.le,ZPair.add,ZPair.neg,ZPair.timesNat] at h ⊢
  rw [Nat.add_comm (x.num.p * y.den) (y.num.n * x.den)]
  exact h

theorem zAddAssoc (a b c : ZPair) : ZPair.eqv ((a.add b).add c) (a.add (b.add c)) := by
  dsimp only [ZPair.eqv,ZPair.add,ZPair.mul,ZPair.neg]
  exact nexprEqOfNorm (fun
    | 0 => a.p
    | 1 => b.p
    | 2 => c.p
    | 3 => a.n
    | 4 => b.n
    | 5 => c.n
    | _ => 0)
    (.add (.add (.add (.var 0) (.var 1)) (.var 2)) (.add (.var 3) (.add (.var 4) (.var 5))))
    (.add (.add (.var 0) (.add (.var 1) (.var 2))) (.add (.add (.var 3) (.var 4)) (.var 5))) rfl

theorem zAddComm (a b : ZPair) : ZPair.eqv (a.add b) (b.add a) := by
  dsimp only [ZPair.eqv,ZPair.add,ZPair.mul,ZPair.neg]
  exact nexprEqOfNorm (fun
    | 0 => a.p
    | 1 => b.p
    | 2 => b.n
    | 3 => a.n
    | _ => 0)
    (.add (.add (.var 0) (.var 1)) (.add (.var 2) (.var 3)))
    (.add (.add (.var 1) (.var 0)) (.add (.var 3) (.var 2))) rfl

theorem zMulAssoc (a b c : ZPair) : ZPair.eqv ((a.mul b).mul c) (a.mul (b.mul c)) := by
  dsimp only [ZPair.eqv,ZPair.add,ZPair.mul,ZPair.neg]
  exact nexprEqOfNorm (fun
    | 0 => a.p
    | 1 => b.p
    | 2 => a.n
    | 3 => b.n
    | 4 => c.p
    | 5 => c.n
    | _ => 0)
    (.add (.add (.mul (.add (.mul (.var 0) (.var 1)) (.mul (.var 2) (.var 3))) (.var 4)) (.mul (.add (.mul (.var 0) (.var 3)) (.mul (.var 2) (.var 1))) (.var 5))) (.add (.mul (.var 0) (.add (.mul (.var 1) (.var 5)) (.mul (.var 3) (.var 4)))) (.mul (.var 2) (.add (.mul (.var 1) (.var 4)) (.mul (.var 3) (.var 5))))))
    (.add (.add (.mul (.var 0) (.add (.mul (.var 1) (.var 4)) (.mul (.var 3) (.var 5)))) (.mul (.var 2) (.add (.mul (.var 1) (.var 5)) (.mul (.var 3) (.var 4))))) (.add (.mul (.add (.mul (.var 0) (.var 1)) (.mul (.var 2) (.var 3))) (.var 5)) (.mul (.add (.mul (.var 0) (.var 3)) (.mul (.var 2) (.var 1))) (.var 4)))) rfl

theorem zMulComm (a b : ZPair) : ZPair.eqv (a.mul b) (b.mul a) := by
  dsimp only [ZPair.eqv,ZPair.add,ZPair.mul,ZPair.neg]
  exact nexprEqOfNorm (fun
    | 0 => a.p
    | 1 => b.p
    | 2 => a.n
    | 3 => b.n
    | _ => 0)
    (.add (.add (.mul (.var 0) (.var 1)) (.mul (.var 2) (.var 3))) (.add (.mul (.var 1) (.var 2)) (.mul (.var 3) (.var 0))))
    (.add (.add (.mul (.var 1) (.var 0)) (.mul (.var 3) (.var 2))) (.add (.mul (.var 0) (.var 3)) (.mul (.var 2) (.var 1)))) rfl

theorem zDistrib (a b c : ZPair) : ZPair.eqv (a.mul (b.add c)) ((a.mul b).add (a.mul c)) := by
  dsimp only [ZPair.eqv,ZPair.add,ZPair.mul,ZPair.neg]
  exact nexprEqOfNorm (fun
    | 0 => a.p
    | 1 => b.p
    | 2 => c.p
    | 3 => a.n
    | 4 => b.n
    | 5 => c.n
    | _ => 0)
    (.add (.add (.mul (.var 0) (.add (.var 1) (.var 2))) (.mul (.var 3) (.add (.var 4) (.var 5)))) (.add (.add (.mul (.var 0) (.var 4)) (.mul (.var 3) (.var 1))) (.add (.mul (.var 0) (.var 5)) (.mul (.var 3) (.var 2)))))
    (.add (.add (.add (.mul (.var 0) (.var 1)) (.mul (.var 3) (.var 4))) (.add (.mul (.var 0) (.var 2)) (.mul (.var 3) (.var 5)))) (.add (.mul (.var 0) (.add (.var 4) (.var 5))) (.mul (.var 3) (.add (.var 1) (.var 2))))) rfl

theorem zAddZero (a : ZPair) : ZPair.eqv (a.add ⟨0,0⟩) a := by
  dsimp only [ZPair.eqv,ZPair.add,ZPair.mul,ZPair.neg]
  exact nexprEqOfNorm (fun
    | 0 => a.p
    | 1 => a.n
    | _ => 0)
    (.add (.add (.var 0) .zero) (.var 1))
    (.add (.var 0) (.add (.var 1) .zero)) rfl


theorem nAddRightCancel {a b k : Nat} (h : a+k = b+k) : a = b := by
  induction k generalizing a b with
  | zero => exact h
  | succ k ih => exact ih (Nat.succ.inj h)


theorem zAddCong {a b c d : ZPair} (hab : ZPair.eqv a b) (hcd : ZPair.eqv c d) :
    ZPair.eqv (a.add c) (b.add d) := by
  dsimp only [ZPair.eqv,ZPair.add] at hab hcd ⊢
  rw [nAddSwap a.p c.p b.n d.n, nAddSwap b.p d.p a.n c.n, hab, hcd]


theorem zMulCongRight {a b : ZPair} (hab : ZPair.eqv a b) (c : ZPair) :
    ZPair.eqv (a.mul c) (b.mul c) := by
  dsimp only [ZPair.eqv,ZPair.mul] at hab ⊢
  have hs : (a.p+b.n)*c.p + (b.p+a.n)*c.n = (b.p+a.n)*c.p + (a.p+b.n)*c.n := by
    rw [hab]
  have e : ((((a.p * c.p) + (a.n * c.n)) + ((b.p * c.n) + (b.n * c.p))) + (((b.p + a.n) * c.p) + ((a.p + b.n) * c.n))) = ((((b.p * c.p) + (b.n * c.n)) + ((a.p * c.n) + (a.n * c.p))) + (((a.p + b.n) * c.p) + ((b.p + a.n) * c.n))) := nexprEqOfNorm (fun
      | 0 => a.p
      | 1 => c.p
      | 2 => a.n
      | 3 => c.n
      | 4 => b.p
      | 5 => b.n
      | _ => 0)
      (.add (.add (.add (.mul (.var 0) (.var 1)) (.mul (.var 2) (.var 3))) (.add (.mul (.var 4) (.var 3)) (.mul (.var 5) (.var 1)))) (.add (.mul (.add (.var 4) (.var 2)) (.var 1)) (.mul (.add (.var 0) (.var 5)) (.var 3))))
      (.add (.add (.add (.mul (.var 4) (.var 1)) (.mul (.var 5) (.var 3))) (.add (.mul (.var 0) (.var 3)) (.mul (.var 2) (.var 1)))) (.add (.mul (.add (.var 0) (.var 5)) (.var 1)) (.mul (.add (.var 4) (.var 2)) (.var 3)))) rfl
  rw [hs] at e
  exact nAddRightCancel e


theorem nSuccMulSuccNeZero (n k : Nat) : (n+1)*(k+1) ≠ 0 := by
  rw [Nat.succ_mul]
  intro h
  have hz := (Nat.eq_zero_of_add_eq_zero h).2
  exact Nat.noConfusion hz

theorem nSuccMulCancel (n m k : Nat) (h : (n+1)*m = (n+1)*k) : m = k := by
  induction m generalizing k with
  | zero =>
      cases k with
      | zero => rfl
      | succ k => exact False.elim (nSuccMulSuccNeZero n k (Eq.symm h))
  | succ m ih =>
      cases k with
      | zero => exact False.elim (nSuccMulSuccNeZero n m h)
      | succ k =>
          rw [Nat.mul_succ, Nat.mul_succ] at h
          exact congrArg Nat.succ (ih k (nAddRightCancel h))


theorem zTrans {a b c : ZPair} (hab : ZPair.eqv a b) (hbc : ZPair.eqv b c) :
    ZPair.eqv a c := by
  dsimp only [ZPair.eqv] at hab hbc ⊢
  have hs : ((a.p + b.n) + (b.p + c.n)) = ((b.p + a.n) + (c.p + b.n)) := by
    rw [hab, hbc]
  have e1 : ((a.p + c.n) + (b.p + b.n)) = ((a.p + b.n) + (b.p + c.n)) := nexprEqOfNorm (fun
      | 0 => a.p
      | 1 => c.n
      | 2 => b.p
      | 3 => b.n
      | _ => 0)
      (.add (.add (.var 0) (.var 1)) (.add (.var 2) (.var 3)))
      (.add (.add (.var 0) (.var 3)) (.add (.var 2) (.var 1))) rfl
  have e2 : ((c.p + a.n) + (b.p + b.n)) = ((b.p + a.n) + (c.p + b.n)) := nexprEqOfNorm (fun
      | 0 => c.p
      | 1 => a.n
      | 2 => b.p
      | 3 => b.n
      | _ => 0)
      (.add (.add (.var 0) (.var 1)) (.add (.var 2) (.var 3)))
      (.add (.add (.var 2) (.var 1)) (.add (.var 0) (.var 3))) rfl
  exact nAddRightCancel (e1.trans (hs.trans e2.symm))


theorem zMulCongLeft {a b : ZPair} (hab : ZPair.eqv a b) (c : ZPair) :
    ZPair.eqv (c.mul a) (c.mul b) := by
  exact zTrans (zMulComm c a) (zTrans (zMulCongRight hab c) (zMulComm b c))

theorem zMulCong {a b c d : ZPair} (hab : ZPair.eqv a b) (hcd : ZPair.eqv c d) :
    ZPair.eqv (a.mul c) (b.mul d) := by
  exact zTrans (zMulCongRight hab c) (zMulCongLeft hcd b)

theorem addNumP (a b : RatQ) : (a.add b).num.p = a.num.p*b.den + b.num.p*a.den := rfl
theorem addNumN (a b : RatQ) : (a.add b).num.n = a.num.n*b.den + b.num.n*a.den := rfl
theorem mulNumP (a b : RatQ) : (a.mul b).num.p = a.num.p*b.num.p + a.num.n*b.num.n := rfl
theorem mulNumN (a b : RatQ) : (a.mul b).num.n = a.num.p*b.num.n + a.num.n*b.num.p := rfl
theorem negNumP (a : RatQ) : (a.neg).num.p = a.num.n := rfl
theorem negNumN (a : RatQ) : (a.neg).num.n = a.num.p := rfl

theorem qAddAssoc (a b c : RatQ) : ((a.add b).add c) ≈ᵣ (a.add (b.add c)) := by
  unfold RatQ.eqv ZPair.eqv
  dsimp only [ZPair.timesNat]
  repeat first | rw [addNumP] | rw [addNumN] | rw [mulNumP] | rw [mulNumN] | rw [denAdd] | rw [denMul]
  exact nexprEqOfNorm (fun
    | 0 => a.num.p
    | 1 => b.den
    | 2 => b.num.p
    | 3 => a.den
    | 4 => c.den
    | 5 => c.num.p
    | 6 => a.num.n
    | 7 => b.num.n
    | 8 => c.num.n
    | _ => 0)
    (.add (.mul (.add (.mul (.add (.mul (.var 0) (.var 1)) (.mul (.var 2) (.var 3))) (.var 4)) (.mul (.var 5) (.mul (.var 3) (.var 1)))) (.mul (.var 3) (.mul (.var 1) (.var 4)))) (.mul (.add (.mul (.var 6) (.mul (.var 1) (.var 4))) (.mul (.add (.mul (.var 7) (.var 4)) (.mul (.var 8) (.var 1))) (.var 3))) (.mul (.mul (.var 3) (.var 1)) (.var 4))))
    (.add (.mul (.add (.mul (.var 0) (.mul (.var 1) (.var 4))) (.mul (.add (.mul (.var 2) (.var 4)) (.mul (.var 5) (.var 1))) (.var 3))) (.mul (.mul (.var 3) (.var 1)) (.var 4))) (.mul (.add (.mul (.add (.mul (.var 6) (.var 1)) (.mul (.var 7) (.var 3))) (.var 4)) (.mul (.var 8) (.mul (.var 3) (.var 1)))) (.mul (.var 3) (.mul (.var 1) (.var 4))))) rfl

theorem qDistrib (a b c : RatQ) : (a.mul (b.add c)) ≈ᵣ ((a.mul b).add (a.mul c)) := by
  unfold RatQ.eqv ZPair.eqv
  dsimp only [ZPair.timesNat]
  repeat first | rw [addNumP] | rw [addNumN] | rw [mulNumP] | rw [mulNumN] | rw [denAdd] | rw [denMul]
  exact nexprEqOfNorm (fun
    | 0 => a.num.p
    | 1 => b.num.p
    | 2 => c.den
    | 3 => c.num.p
    | 4 => b.den
    | 5 => a.num.n
    | 6 => b.num.n
    | 7 => c.num.n
    | 8 => a.den
    | _ => 0)
    (.add (.mul (.add (.mul (.var 0) (.add (.mul (.var 1) (.var 2)) (.mul (.var 3) (.var 4)))) (.mul (.var 5) (.add (.mul (.var 6) (.var 2)) (.mul (.var 7) (.var 4))))) (.mul (.mul (.var 8) (.var 4)) (.mul (.var 8) (.var 2)))) (.mul (.add (.mul (.add (.mul (.var 0) (.var 6)) (.mul (.var 5) (.var 1))) (.mul (.var 8) (.var 2))) (.mul (.add (.mul (.var 0) (.var 7)) (.mul (.var 5) (.var 3))) (.mul (.var 8) (.var 4)))) (.mul (.var 8) (.mul (.var 4) (.var 2)))))
    (.add (.mul (.add (.mul (.add (.mul (.var 0) (.var 1)) (.mul (.var 5) (.var 6))) (.mul (.var 8) (.var 2))) (.mul (.add (.mul (.var 0) (.var 3)) (.mul (.var 5) (.var 7))) (.mul (.var 8) (.var 4)))) (.mul (.var 8) (.mul (.var 4) (.var 2)))) (.mul (.add (.mul (.var 0) (.add (.mul (.var 6) (.var 2)) (.mul (.var 7) (.var 4)))) (.mul (.var 5) (.add (.mul (.var 1) (.var 2)) (.mul (.var 3) (.var 4))))) (.mul (.mul (.var 8) (.var 4)) (.mul (.var 8) (.var 2))))) rfl


theorem timesTimes (a : ZPair) (u v : Nat) : (a.timesNat u).timesNat v = a.timesNat (u*v) := by
  cases a
  unfold ZPair.timesNat
  rw [nMulAssoc, nMulAssoc]

theorem timesCong {a b : ZPair} (h : a.eqv b) (t : Nat) : (a.timesNat t).eqv (b.timesNat t) := by
  unfold ZPair.eqv ZPair.timesNat at *
  rw [← nAddMul, ← nAddMul, h]

theorem zCancelScale {a c : ZPair} (d u v : Nat)
    (h : ZPair.eqv (a.timesNat ((d+1)*u)) (c.timesNat ((d+1)*v))) :
    ZPair.eqv (a.timesNat u) (c.timesNat v) := by
  unfold ZPair.eqv ZPair.timesNat at h ⊢
  change a.p*((d+1)*u) + c.n*((d+1)*v) = c.p*((d+1)*v) + a.n*((d+1)*u) at h
  change a.p*u + c.n*v = c.p*v + a.n*u
  rw [← nMulAssoc a.p (d+1) u, Nat.mul_comm a.p (d+1), nMulAssoc (d+1) a.p u,
      ← nMulAssoc c.n (d+1) v, Nat.mul_comm c.n (d+1), nMulAssoc (d+1) c.n v,
      ← nMulAssoc c.p (d+1) v, Nat.mul_comm c.p (d+1), nMulAssoc (d+1) c.p v,
      ← nMulAssoc a.n (d+1) u, Nat.mul_comm a.n (d+1), nMulAssoc (d+1) a.n u,
      ← nMulAdd, ← nMulAdd] at h
  exact nSuccMulCancel d (a.p*u + c.n*v) (c.p*v + a.n*u) h

theorem qTrans {a b c : RatQ} (hab : a ≈ᵣ b) (hbc : b ≈ᵣ c) : a ≈ᵣ c := by
  have h1 := timesCong hab c.den
  rw [timesTimes, timesTimes, Nat.mul_comm a.den c.den] at h1
  have h2 := timesCong hbc a.den
  rw [timesTimes, timesTimes] at h2
  exact zCancelScale b.predDen c.den a.den (zTrans h1 h2)

theorem qAddCongRight {a b : RatQ} (h : a ≈ᵣ b) (c : RatQ) :
    (a.add c) ≈ᵣ (b.add c) := by
  change a.num.p*b.den + b.num.n*a.den = b.num.p*a.den + a.num.n*b.den at h
  unfold RatQ.eqv ZPair.eqv
  rw [denAdd, denAdd]
  change (a.num.p*c.den + c.num.p*a.den)*(b.den*c.den) + (b.num.n*c.den + c.num.n*b.den)*(a.den*c.den) = (b.num.p*c.den + c.num.p*b.den)*(a.den*c.den) + (a.num.n*c.den + c.num.n*a.den)*(b.den*c.den)
  have hs : (c.den*c.den)*(a.num.p*b.den + b.num.n*a.den) + (c.num.p*a.den*b.den*c.den + c.num.n*a.den*b.den*c.den) = (c.den*c.den)*(b.num.p*a.den + a.num.n*b.den) + (c.num.p*a.den*b.den*c.den + c.num.n*a.den*b.den*c.den) := by
    rw [h]
  have e1 : (a.num.p*c.den + c.num.p*a.den)*(b.den*c.den) + (b.num.n*c.den + c.num.n*b.den)*(a.den*c.den) = (c.den*c.den)*(a.num.p*b.den + b.num.n*a.den) + (c.num.p*a.den*b.den*c.den + c.num.n*a.den*b.den*c.den) :=
    nexprEqOfNorm (fun
    | 0 => a.num.p
    | 1 => a.num.n
    | 2 => b.num.p
    | 3 => b.num.n
    | 4 => c.num.p
    | 5 => c.num.n
    | 6 => a.den
    | 7 => b.den
    | 8 => c.den
    | _ => 0) (.add (.mul (.add (.mul (.var 0) (.var 8)) (.mul (.var 4) (.var 6))) (.mul (.var 7) (.var 8))) (.mul (.add (.mul (.var 3) (.var 8)) (.mul (.var 5) (.var 7))) (.mul (.var 6) (.var 8)))) (.add (.mul (.mul (.var 8) (.var 8)) (.add (.mul (.var 0) (.var 7)) (.mul (.var 3) (.var 6)))) (.add (.mul (.mul (.mul (.var 4) (.var 6)) (.var 7)) (.var 8)) (.mul (.mul (.mul (.var 5) (.var 6)) (.var 7)) (.var 8)))) rfl
  have e2 : (b.num.p*c.den + c.num.p*b.den)*(a.den*c.den) + (a.num.n*c.den + c.num.n*a.den)*(b.den*c.den) = (c.den*c.den)*(b.num.p*a.den + a.num.n*b.den) + (c.num.p*a.den*b.den*c.den + c.num.n*a.den*b.den*c.den) :=
    nexprEqOfNorm (fun
    | 0 => a.num.p
    | 1 => a.num.n
    | 2 => b.num.p
    | 3 => b.num.n
    | 4 => c.num.p
    | 5 => c.num.n
    | 6 => a.den
    | 7 => b.den
    | 8 => c.den
    | _ => 0) (.add (.mul (.add (.mul (.var 2) (.var 8)) (.mul (.var 4) (.var 7))) (.mul (.var 6) (.var 8))) (.mul (.add (.mul (.var 1) (.var 8)) (.mul (.var 5) (.var 6))) (.mul (.var 7) (.var 8)))) (.add (.mul (.mul (.var 8) (.var 8)) (.add (.mul (.var 2) (.var 6)) (.mul (.var 1) (.var 7)))) (.add (.mul (.mul (.mul (.var 4) (.var 6)) (.var 7)) (.var 8)) (.mul (.mul (.mul (.var 5) (.var 6)) (.var 7)) (.var 8)))) rfl
  exact e1.trans (hs.trans e2.symm)

theorem qAddCongLeft {a b : RatQ} (h : a ≈ᵣ b) (c : RatQ) :
    (c.add a) ≈ᵣ (c.add b) := by
  exact qTrans (qAddComm c a) (qTrans (qAddCongRight h c) (qAddComm b c))

theorem qAddCong {a b c d : RatQ} (hab : a ≈ᵣ b) (hcd : c ≈ᵣ d) :
    (a.add c) ≈ᵣ (b.add d) := by
  exact qTrans (qAddCongRight hab c) (qAddCongLeft hcd b)

theorem qMulCongRight {a b : RatQ} (h : a ≈ᵣ b) (c : RatQ) :
    (a.mul c) ≈ᵣ (b.mul c) := by
  change a.num.p*b.den + b.num.n*a.den = b.num.p*a.den + a.num.n*b.den at h
  unfold RatQ.eqv ZPair.eqv
  rw [denMul, denMul]
  change (a.num.p*c.num.p + a.num.n*c.num.n)*(b.den*c.den) + (b.num.p*c.num.n + b.num.n*c.num.p)*(a.den*c.den) = (b.num.p*c.num.p + b.num.n*c.num.n)*(a.den*c.den) + (a.num.p*c.num.n + a.num.n*c.num.p)*(b.den*c.den)
  have hs : c.num.p*c.den*(a.num.p*b.den + b.num.n*a.den) + c.num.n*c.den*(b.num.p*a.den + a.num.n*b.den) = c.num.p*c.den*(b.num.p*a.den + a.num.n*b.den) + c.num.n*c.den*(a.num.p*b.den + b.num.n*a.den) := by
    rw [h]
  have e1 : (a.num.p*c.num.p + a.num.n*c.num.n)*(b.den*c.den) + (b.num.p*c.num.n + b.num.n*c.num.p)*(a.den*c.den) = c.num.p*c.den*(a.num.p*b.den + b.num.n*a.den) + c.num.n*c.den*(b.num.p*a.den + a.num.n*b.den) :=
    nexprEqOfNorm (fun
    | 0 => a.num.p
    | 1 => a.num.n
    | 2 => b.num.p
    | 3 => b.num.n
    | 4 => c.num.p
    | 5 => c.num.n
    | 6 => a.den
    | 7 => b.den
    | 8 => c.den
    | _ => 0) (.add (.mul (.add (.mul (.var 0) (.var 4)) (.mul (.var 1) (.var 5))) (.mul (.var 7) (.var 8))) (.mul (.add (.mul (.var 2) (.var 5)) (.mul (.var 3) (.var 4))) (.mul (.var 6) (.var 8)))) (.add (.mul (.mul (.var 4) (.var 8)) (.add (.mul (.var 0) (.var 7)) (.mul (.var 3) (.var 6)))) (.mul (.mul (.var 5) (.var 8)) (.add (.mul (.var 2) (.var 6)) (.mul (.var 1) (.var 7))))) rfl
  have e2 : (b.num.p*c.num.p + b.num.n*c.num.n)*(a.den*c.den) + (a.num.p*c.num.n + a.num.n*c.num.p)*(b.den*c.den) = c.num.p*c.den*(b.num.p*a.den + a.num.n*b.den) + c.num.n*c.den*(a.num.p*b.den + b.num.n*a.den) :=
    nexprEqOfNorm (fun
    | 0 => a.num.p
    | 1 => a.num.n
    | 2 => b.num.p
    | 3 => b.num.n
    | 4 => c.num.p
    | 5 => c.num.n
    | 6 => a.den
    | 7 => b.den
    | 8 => c.den
    | _ => 0) (.add (.mul (.add (.mul (.var 2) (.var 4)) (.mul (.var 3) (.var 5))) (.mul (.var 6) (.var 8))) (.mul (.add (.mul (.var 0) (.var 5)) (.mul (.var 1) (.var 4))) (.mul (.var 7) (.var 8)))) (.add (.mul (.mul (.var 4) (.var 8)) (.add (.mul (.var 2) (.var 6)) (.mul (.var 1) (.var 7)))) (.mul (.mul (.var 5) (.var 8)) (.add (.mul (.var 0) (.var 7)) (.mul (.var 3) (.var 6))))) rfl
  exact e1.trans (hs.trans e2.symm)

theorem qMulCongLeft {a b : RatQ} (h : a ≈ᵣ b) (c : RatQ) :
    (c.mul a) ≈ᵣ (c.mul b) := by
  exact qTrans (qMulComm c a) (qTrans (qMulCongRight h c) (qMulComm b c))

theorem qMulCong {a b c d : RatQ} (hab : a ≈ᵣ b) (hcd : c ≈ᵣ d) :
    (a.mul c) ≈ᵣ (b.mul d) := by
  exact qTrans (qMulCongRight hab c) (qMulCongLeft hcd b)


instance qeqvTransInst : Trans RatQ.eqv RatQ.eqv RatQ.eqv where
  trans := qTrans

theorem qAddSwap (a b c d : RatQ) : ((a.add b).add (c.add d)) ≈ᵣ ((a.add c).add (b.add d)) := by
  calc
    ((a.add b).add (c.add d)) ≈ᵣ (a.add (b.add (c.add d))) := qAddAssoc a b (c.add d)
    _ ≈ᵣ (a.add ((b.add c).add d)) := qAddCongLeft (qSymm (qAddAssoc b c d)) a
    _ ≈ᵣ (a.add ((c.add b).add d)) := qAddCongLeft (qAddCongRight (qAddComm b c) d) a
    _ ≈ᵣ (a.add (c.add (b.add d))) := qAddCongLeft (qAddAssoc c b d) a
    _ ≈ᵣ ((a.add c).add (b.add d)) := qSymm (qAddAssoc a c (b.add d))

theorem qAddZeroLeft (a : RatQ) : ((RatQ.whole 0).add a) ≈ᵣ a := by
  exact qTrans (qAddComm _ _) (qAddZero a)

abbrev qsum {n : Nat} (f : Ix n → RatQ) := sumI qo.zero qo.add n f

theorem sumCong {n} {f g : Ix n → RatQ} (h : ∀ i, f i ≈ᵣ g i) : qsum f ≈ᵣ qsum g := by
  induction n with
  | zero => exact qRefl _
  | succ n ih => exact qAddCong (h .z) (ih (fun i => h (.s i)))

theorem sumZero {n} : qsum (fun _ : Ix n => qo.zero) ≈ᵣ qo.zero := by
  induction n with
  | zero => exact qRefl _
  | succ n ih =>
      exact qTrans (qAddCong (qRefl _) ih) (qAddZero _)

theorem sumAdd {n} (f g : Ix n → RatQ) :
    qsum (fun i => (f i).add (g i)) ≈ᵣ (qsum f).add (qsum g) := by
  induction n with
  | zero => exact qSymm (qAddZero _)
  | succ n ih =>
      calc
        qsum (fun i : Ix (n+1) => (f i).add (g i))
            ≈ᵣ ((f .z).add (g .z)).add ((qsum (fun i : Ix n => f (.s i))).add (qsum (fun i : Ix n => g (.s i)))) :=
          qAddCong (qRefl _) (ih (fun i => f (.s i)) (fun i => g (.s i)))
        _ ≈ᵣ ((f .z).add (qsum (fun i : Ix n => f (.s i)))).add ((g .z).add (qsum (fun i : Ix n => g (.s i)))) :=
          qAddSwap _ _ _ _
        _ ≈ᵣ (qsum f).add (qsum g) := qRefl _

theorem sumMul {n} (s : RatQ) (f : Ix n → RatQ) :
    qsum (fun i => s.mul (f i)) ≈ᵣ s.mul (qsum f) := by
  induction n with
  | zero => exact qSymm (qMulZero s)
  | succ n ih =>
      calc
        qsum (fun i : Ix (n+1) => s.mul (f i))
            ≈ᵣ (s.mul (f .z)).add (s.mul (qsum (fun i : Ix n => f (.s i)))) :=
          qAddCong (qRefl _) (ih (fun i => f (.s i)))
        _ ≈ᵣ s.mul ((f .z).add (qsum (fun i : Ix n => f (.s i)))) := qSymm (qDistrib s _ _)
        _ ≈ᵣ s.mul (qsum f) := qRefl _

theorem mulSum {n} (f : Ix n → RatQ) (s : RatQ) :
    qsum (fun i => (f i).mul s) ≈ᵣ (qsum f).mul s := by
  calc
    qsum (fun i => (f i).mul s) ≈ᵣ qsum (fun i => s.mul (f i)) := sumCong (fun i => qMulComm _ _)
    _ ≈ᵣ s.mul (qsum f) := sumMul s f
    _ ≈ᵣ (qsum f).mul s := qMulComm _ _

theorem sumNeg {n} (f : Ix n → RatQ) :
    qsum (fun i => (f i).neg) ≈ᵣ (qsum f).neg := by
  induction n with
  | zero => exact qRefl _
  | succ n ih =>
      calc
        qsum (fun i : Ix (n+1) => (f i).neg)
            ≈ᵣ ((f .z).neg).add ((qsum (fun i : Ix n => f (.s i))).neg) :=
          qAddCong (qRefl _) (ih (fun i => f (.s i)))
        _ ≈ᵣ ((f .z).add (qsum (fun i : Ix n => f (.s i)))).neg := qSymm (qNegAdd _ _)
        _ ≈ᵣ (qsum f).neg := qRefl _

theorem sumSwap {n m : Nat} (F : Ix n → Ix m → RatQ) :
    qsum (fun i => qsum (fun j => F i j)) ≈ᵣ
      qsum (fun j => qsum (fun i => F i j)) := by
  induction n with
  | zero => exact qSymm sumZero
  | succ n ih =>
      calc
        qsum (fun i : Ix (n+1) => qsum (fun j => F i j))
            ≈ᵣ (qsum (fun j => F .z j)).add
              (qsum (fun j => qsum (fun i : Ix n => F (.s i) j))) :=
          qAddCong (qRefl _) (ih (fun i => F (.s i)))
        _ ≈ᵣ qsum (fun j => qsum (fun i : Ix (n+1) => F i j)) :=
          qSymm (sumAdd (fun j => F .z j) (fun j => qsum (fun i : Ix n => F (.s i) j)))


theorem qDistribRight (a b c : RatQ) : ((a.add b).mul c) ≈ᵣ ((a.mul c).add (b.mul c)) := by
  calc
    ((a.add b).mul c) ≈ᵣ (c.mul (a.add b)) := qMulComm _ _
    _ ≈ᵣ ((c.mul a).add (c.mul b)) := qDistrib c a b
    _ ≈ᵣ ((a.mul c).add (b.mul c)) := qAddCong (qMulComm _ _) (qMulComm _ _)

theorem qNegAddCancel (a : RatQ) : ((a.neg).add a) ≈ᵣ RatQ.whole 0 := by
  exact qTrans (qAddComm _ _) (qAddNeg a)

theorem qAddCancelLeft {a b c : RatQ} (h : (c.add a) ≈ᵣ (c.add b)) : a ≈ᵣ b := by
  calc
    a ≈ᵣ ((RatQ.whole 0).add a) := qSymm (qAddZeroLeft a)
    _ ≈ᵣ (((c.neg).add c).add a) := qSymm (qAddCongRight (qNegAddCancel c) a)
    _ ≈ᵣ ((c.neg).add (c.add a)) := qAddAssoc _ _ _
    _ ≈ᵣ ((c.neg).add (c.add b)) := qAddCongLeft h _
    _ ≈ᵣ (((c.neg).add c).add b) := qSymm (qAddAssoc _ _ _)
    _ ≈ᵣ ((RatQ.whole 0).add b) := qAddCongRight (qNegAddCancel c) b
    _ ≈ᵣ b := qAddZeroLeft b

theorem mRefl {m n : Nat} (X : QMat m n) : X ≈ₘ X := by
  exact fun i j => qRefl _

theorem mSymm {m n : Nat} {X Y : QMat m n} (h : X ≈ₘ Y) : Y ≈ₘ X := by
  exact fun i j => qSymm (h i j)

theorem mTrans {m n : Nat} {X Y Z : QMat m n} (hxy : X ≈ₘ Y) (hyz : Y ≈ₘ Z) : X ≈ₘ Z := by
  exact fun i j => qTrans (hxy i j) (hyz i j)

instance qmeqvTransInst {m n : Nat} : Trans (@qeq m n) (@qeq m n) (@qeq m n) where
  trans := mTrans

theorem mAddCong {m n : Nat} {X Y U V : QMat m n} (hxy : X ≈ₘ Y) (huv : U ≈ₘ V) :
    (X +ₘ U) ≈ₘ (Y +ₘ V) := by
  exact fun i j => qAddCong (hxy i j) (huv i j)

theorem mMulCong {m k n : Nat} {X Y : QMat m k} {U V : QMat k n}
    (hxy : X ≈ₘ Y) (huv : U ≈ₘ V) : (X ⬝ U) ≈ₘ (Y ⬝ V) := by
  exact fun i j => sumCong (fun t => qMulCong (hxy i t) (huv t j))

theorem mAssoc {m k l n : Nat} (X : QMat m k) (Y : QMat k l) (Z : QMat l n) :
    ((X ⬝ Y) ⬝ Z) ≈ₘ (X ⬝ (Y ⬝ Z)) := by
  intro i j
  calc
    qsum (fun v : Ix l => (qsum (fun t : Ix k => (X i t).mul (Y t v))).mul (Z v j))
        ≈ᵣ qsum (fun v : Ix l => qsum (fun t : Ix k => ((X i t).mul (Y t v)).mul (Z v j))) :=
      sumCong (fun v => qSymm (mulSum (fun t : Ix k => (X i t).mul (Y t v)) (Z v j)))
    _ ≈ᵣ qsum (fun t : Ix k => qsum (fun v : Ix l => ((X i t).mul (Y t v)).mul (Z v j))) :=
      sumSwap (fun v t => ((X i t).mul (Y t v)).mul (Z v j))
    _ ≈ᵣ qsum (fun t : Ix k => qsum (fun v : Ix l => (X i t).mul ((Y t v).mul (Z v j)))) :=
      sumCong (fun t => sumCong (fun v => qMulAssoc _ _ _))
    _ ≈ᵣ qsum (fun t : Ix k => (X i t).mul (qsum (fun v : Ix l => (Y t v).mul (Z v j)))) :=
      sumCong (fun t => sumMul _ _)
    _ ≈ᵣ qsum (fun t : Ix k => (X i t).mul ((Y ⬝ Z) t j)) := qRefl _

theorem mDistribLeft {m k n : Nat} (X : QMat m k) (Y Z : QMat k n) :
    (X ⬝ (Y +ₘ Z)) ≈ₘ ((X ⬝ Y) +ₘ (X ⬝ Z)) := by
  intro i j
  calc
    qsum (fun t : Ix k => (X i t).mul ((Y t j).add (Z t j)))
        ≈ᵣ qsum (fun t : Ix k => ((X i t).mul (Y t j)).add ((X i t).mul (Z t j))) :=
      sumCong (fun t => qDistrib _ _ _)
    _ ≈ᵣ (qsum (fun t : Ix k => (X i t).mul (Y t j))).add
        (qsum (fun t : Ix k => (X i t).mul (Z t j))) := sumAdd _ _

theorem mDistribRight {m k n : Nat} (X Y : QMat m k) (Z : QMat k n) :
    ((X +ₘ Y) ⬝ Z) ≈ₘ ((X ⬝ Z) +ₘ (Y ⬝ Z)) := by
  intro i j
  calc
    qsum (fun t : Ix k => ((X i t).add (Y i t)).mul (Z t j))
        ≈ᵣ qsum (fun t : Ix k => ((X i t).mul (Z t j)).add ((Y i t).mul (Z t j))) :=
      sumCong (fun t => qDistribRight _ _ _)
    _ ≈ᵣ (qsum (fun t : Ix k => (X i t).mul (Z t j))).add
        (qsum (fun t : Ix k => (Y i t).mul (Z t j))) := sumAdd _ _

theorem mMulZeroLeft {m k n : Nat} (X : QMat k n) :
    ((Oq m k) ⬝ X) ≈ₘ Oq m n := by
  intro i j
  calc
    qsum (fun t : Ix k => (qo.zero).mul (X t j))
        ≈ᵣ qsum (fun _ : Ix k => qo.zero) :=
      sumCong (fun t => qTrans (qMulComm _ _) (qMulZero _))
    _ ≈ᵣ qo.zero := sumZero

theorem mMulZeroRight {m k n : Nat} (X : QMat m k) :
    (X ⬝ (Oq k n)) ≈ₘ Oq m n := by
  intro i j
  calc
    qsum (fun t : Ix k => (X i t).mul qo.zero)
        ≈ᵣ qsum (fun _ : Ix k => qo.zero) := sumCong (fun t => qMulZero _)
    _ ≈ᵣ qo.zero := sumZero

theorem mAddZero {m n : Nat} (X : QMat m n) : (X +ₘ Oq m n) ≈ₘ X := by
  exact fun i j => qAddZero _

theorem mAddZeroLeft {m n : Nat} (X : QMat m n) : ((Oq m n) +ₘ X) ≈ₘ X := by
  exact fun i j => qAddZeroLeft _

theorem mAddComm {m n : Nat} (X Y : QMat m n) : (X +ₘ Y) ≈ₘ (Y +ₘ X) := by
  exact fun i j => qAddComm _ _

theorem mAddAssoc {m n : Nat} (X Y Z : QMat m n) :
    ((X +ₘ Y) +ₘ Z) ≈ₘ (X +ₘ (Y +ₘ Z)) := by
  exact fun i j => qAddAssoc _ _ _

theorem mAddCancelLeft {m n : Nat} {X Y C : QMat m n}
    (h : (C +ₘ X) ≈ₘ (C +ₘ Y)) : X ≈ₘ Y := by
  exact fun i j => qAddCancelLeft (h i j)


theorem affine_eval       : Lock.affine_eval := by
  intro n n' m m' S T a a' h x
  calc
    (T ⬝ evalA a x) ≈ₘ ((T ⬝ (a.W ⬝ x)) +ₘ (T ⬝ a.b)) := mDistribLeft T (a.W ⬝ x) a.b
    _ ≈ₘ (((T ⬝ a.W) ⬝ x) +ₘ (T ⬝ a.b)) := mAddCong (mSymm (mAssoc T a.W x)) (mRefl _)
    _ ≈ₘ (((a'.W ⬝ S) ⬝ x) +ₘ a'.b) := mAddCong (mMulCong h.1 (mRefl x)) h.2
    _ ≈ₘ ((a'.W ⬝ (S ⬝ x)) +ₘ a'.b) := mAddCong (mAssoc a'.W S x) (mRefl _)
    _ ≈ₘ evalA a' (S ⬝ x) := mRefl _

theorem affine_comp       : Lock.affine_comp := by
  intro n n' h h' m m' S M T a a' b b' ha hb
  constructor
  · calc
      (T ⬝ (comp b a).W) ≈ₘ ((T ⬝ b.W) ⬝ a.W) := mSymm (mAssoc T b.W a.W)
      _ ≈ₘ ((b'.W ⬝ M) ⬝ a.W) := mMulCong hb.1 (mRefl _)
      _ ≈ₘ (b'.W ⬝ (M ⬝ a.W)) := mAssoc b'.W M a.W
      _ ≈ₘ (b'.W ⬝ (a'.W ⬝ S)) := mMulCong (mRefl _) ha.1
      _ ≈ₘ ((b'.W ⬝ a'.W) ⬝ S) := mSymm (mAssoc b'.W a'.W S)
      _ ≈ₘ ((comp b' a').W ⬝ S) := mRefl _
  · calc
      (T ⬝ (comp b a).b) ≈ₘ ((T ⬝ (b.W ⬝ a.b)) +ₘ (T ⬝ b.b)) := mDistribLeft T (b.W ⬝ a.b) b.b
      _ ≈ₘ (((T ⬝ b.W) ⬝ a.b) +ₘ (T ⬝ b.b)) := mAddCong (mSymm (mAssoc T b.W a.b)) (mRefl _)
      _ ≈ₘ (((b'.W ⬝ M) ⬝ a.b) +ₘ b'.b) := mAddCong (mMulCong hb.1 (mRefl _)) hb.2
      _ ≈ₘ ((b'.W ⬝ (M ⬝ a.b)) +ₘ b'.b) := mAddCong (mAssoc b'.W M a.b) (mRefl _)
      _ ≈ₘ ((b'.W ⬝ a'.b) +ₘ b'.b) := mAddCong (mMulCong (mRefl _) ha.2) (mRefl _)
      _ ≈ₘ (comp b' a').b := mRefl _


theorem edit_iff          : Lock.edit_iff := by
  intro n n' m m' S T a e a' e' ha
  constructor
  · intro he
    constructor
    · have hw : (((a'.W ⬝ S) +ₘ (T ⬝ e.W)) ≈ₘ ((a'.W ⬝ S) +ₘ (e'.W ⬝ S))) := by
        calc
          ((a'.W ⬝ S) +ₘ (T ⬝ e.W)) ≈ₘ ((T ⬝ a.W) +ₘ (T ⬝ e.W)) :=
            mSymm (mAddCong ha.1 (mRefl _))
          _ ≈ₘ (T ⬝ (a.W +ₘ e.W)) := mSymm (mDistribLeft T a.W e.W)
          _ ≈ₘ ((a'.W +ₘ e'.W) ⬝ S) := he.1
          _ ≈ₘ ((a'.W ⬝ S) +ₘ (e'.W ⬝ S)) := mDistribRight a'.W e'.W S
      exact mAddCancelLeft hw
    · have hb : ((a'.b +ₘ (T ⬝ e.b)) ≈ₘ (a'.b +ₘ e'.b)) := by
        calc
          (a'.b +ₘ (T ⬝ e.b)) ≈ₘ ((T ⬝ a.b) +ₘ (T ⬝ e.b)) :=
            mSymm (mAddCong ha.2 (mRefl _))
          _ ≈ₘ (T ⬝ (a.b +ₘ e.b)) := mSymm (mDistribLeft T a.b e.b)
          _ ≈ₘ (a'.b +ₘ e'.b) := he.2
      exact mAddCancelLeft hb
  · intro he
    constructor
    · calc
        (T ⬝ (edit a e).W) ≈ₘ ((T ⬝ a.W) +ₘ (T ⬝ e.W)) := mDistribLeft T a.W e.W
        _ ≈ₘ ((a'.W ⬝ S) +ₘ (e'.W ⬝ S)) := mAddCong ha.1 he.1
        _ ≈ₘ ((a'.W +ₘ e'.W) ⬝ S) := mSymm (mDistribRight a'.W e'.W S)
        _ ≈ₘ ((edit a' e').W ⬝ S) := mRefl _
    · calc
        (T ⬝ (edit a e).b) ≈ₘ ((T ⬝ a.b) +ₘ (T ⬝ e.b)) := mDistribLeft T a.b e.b
        _ ≈ₘ (a'.b +ₘ e'.b) := mAddCong ha.2 he.2
        _ ≈ₘ (edit a' e').b := mRefl _


theorem lora_span         : Lock.lora_span := by
  intro m r d k W B A U hAU
  have hBAU : (((B ⬝ A) ⬝ U) ≈ₘ Oq m k) := by
    calc
      ((B ⬝ A) ⬝ U) ≈ₘ (B ⬝ (A ⬝ U)) := mAssoc B A U
      _ ≈ₘ (B ⬝ Oq r k) := mMulCong (mRefl _) hAU
      _ ≈ₘ Oq m k := mMulZeroRight B
  constructor
  · exact hBAU
  · intro c x hx
    have hz : (((B ⬝ A) ⬝ x) ≈ₘ Oq m 1) := by
      calc
        ((B ⬝ A) ⬝ x) ≈ₘ ((B ⬝ A) ⬝ (U ⬝ c)) := mMulCong (mRefl _) hx
        _ ≈ₘ (((B ⬝ A) ⬝ U) ⬝ c) := mSymm (mAssoc (B ⬝ A) U c)
        _ ≈ₘ ((Oq m k) ⬝ c) := mMulCong hBAU (mRefl _)
        _ ≈ₘ Oq m 1 := mMulZeroLeft c
    calc
      ((W +ₘ (B ⬝ A)) ⬝ x) ≈ₘ ((W ⬝ x) +ₘ ((B ⬝ A) ⬝ x)) := mDistribRight W (B ⬝ A) x
      _ ≈ₘ ((W ⬝ x) +ₘ Oq m 1) := mAddCong (mRefl _) hz
      _ ≈ₘ (W ⬝ x) := mAddZero _


theorem qSubSubSwap (x a b : RatQ) : ((x.sub a).sub (x.sub b)) ≈ᵣ (b.sub a) := by
  calc
    ((x.sub a).sub (x.sub b)) ≈ᵣ ((x.add a.neg).add ((x.add b.neg).neg)) := qRefl _
    _ ≈ᵣ ((x.add a.neg).add ((x.neg).add (b.neg.neg))) := qAddCongLeft (qNegAdd x b.neg) _
    _ ≈ᵣ ((x.add a.neg).add ((x.neg).add b)) := qAddCongLeft (qAddCongLeft (qNegNeg b) x.neg) _
    _ ≈ᵣ ((x.add x.neg).add (a.neg.add b)) := qAddSwap x a.neg x.neg b
    _ ≈ᵣ ((RatQ.whole 0).add (a.neg.add b)) := qAddCongRight (qAddNeg x) _
    _ ≈ᵣ (a.neg.add b) := qAddZeroLeft _
    _ ≈ᵣ (b.add a.neg) := qAddComm _ _
    _ ≈ᵣ (b.sub a) := qRefl _

theorem qSubZeroIff (a b : RatQ) : (a.sub b) ≈ᵣ RatQ.whole 0 ↔ a ≈ᵣ b := by
  constructor
  · intro h
    calc
      a ≈ᵣ (a.add (RatQ.whole 0)) := qSymm (qAddZero a)
      _ ≈ᵣ (a.add (b.neg.add b)) := qSymm (qAddCongLeft (qNegAddCancel b) a)
      _ ≈ᵣ ((a.add b.neg).add b) := qSymm (qAddAssoc a b.neg b)
      _ ≈ᵣ ((RatQ.whole 0).add b) := qAddCongRight h b
      _ ≈ᵣ b := qAddZeroLeft b
  · intro h
    calc
      (a.sub b) ≈ᵣ (b.sub b) := qAddCongRight h b.neg
      _ ≈ᵣ RatQ.whole 0 := qAddNeg b

theorem qMulNegRight (a b : RatQ) : (a.mul b.neg) ≈ᵣ ((a.mul b).neg) := by
  calc
    (a.mul b.neg) ≈ᵣ (b.neg.mul a) := qMulComm _ _
    _ ≈ᵣ ((b.mul a).neg) := qNegMul b a
    _ ≈ᵣ ((a.mul b).neg) := qNegCong (qMulComm b a)

theorem mSubZeroIff {m n : Nat} (X Y : QMat m n) :
    (X -ₘ Y) ≈ₘ Oq m n ↔ X ≈ₘ Y := by
  constructor
  · intro h i j
    exact (qSubZeroIff _ _).1 (h i j)
  · intro h i j
    exact (qSubZeroIff _ _).2 (h i j)

theorem mDistribLeftSub {m k n : Nat} (X : QMat m k) (Y Z : QMat k n) :
    (X ⬝ (Y -ₘ Z)) ≈ₘ ((X ⬝ Y) -ₘ (X ⬝ Z)) := by
  intro i j
  calc
    qsum (fun t : Ix k => (X i t).mul ((Y t j).sub (Z t j)))
        ≈ᵣ qsum (fun t : Ix k => ((X i t).mul (Y t j)).add ((X i t).mul (Z t j).neg)) :=
      sumCong (fun t => qDistrib _ _ _)
    _ ≈ᵣ qsum (fun t : Ix k => ((X i t).mul (Y t j)).add (((X i t).mul (Z t j)).neg)) :=
      sumCong (fun t => qAddCong (qRefl _) (qMulNegRight _ _))
    _ ≈ᵣ (qsum (fun t : Ix k => (X i t).mul (Y t j))).add
        (qsum (fun t : Ix k => ((X i t).mul (Z t j)).neg)) := sumAdd _ _
    _ ≈ᵣ (qsum (fun t : Ix k => (X i t).mul (Y t j))).add
        ((qsum (fun t : Ix k => (X i t).mul (Z t j))).neg) :=
      qAddCong (qRefl _) (sumNeg _)
    _ ≈ᵣ ((X ⬝ Y) i j).sub ((X ⬝ Z) i j) := qRefl _

theorem mDistribRightSub {m k n : Nat} (X Y : QMat m k) (Z : QMat k n) :
    ((X -ₘ Y) ⬝ Z) ≈ₘ ((X ⬝ Z) -ₘ (Y ⬝ Z)) := by
  intro i j
  calc
    qsum (fun t : Ix k => ((X i t).sub (Y i t)).mul (Z t j))
        ≈ᵣ qsum (fun t : Ix k => ((X i t).mul (Z t j)).add (((Y i t).neg).mul (Z t j))) :=
      sumCong (fun t => qDistribRight _ _ _)
    _ ≈ᵣ qsum (fun t : Ix k => ((X i t).mul (Z t j)).add (((Y i t).mul (Z t j)).neg)) :=
      sumCong (fun t => qAddCong (qRefl _) (qNegMul _ _))
    _ ≈ᵣ (qsum (fun t : Ix k => (X i t).mul (Z t j))).add
        (qsum (fun t : Ix k => ((Y i t).mul (Z t j)).neg)) := sumAdd _ _
    _ ≈ᵣ (qsum (fun t : Ix k => (X i t).mul (Z t j))).add
        ((qsum (fun t : Ix k => (Y i t).mul (Z t j))).neg) :=
      qAddCong (qRefl _) (sumNeg _)
    _ ≈ᵣ ((X ⬝ Z) i j).sub ((Y ⬝ Z) i j) := qRefl _

theorem mNegCong {m n : Nat} {X Y : QMat m n} (h : X ≈ₘ Y) :
    (fun i j => (X i j).neg) ≈ₘ (fun i j => (Y i j).neg) := by
  exact fun i j => qNegCong (h i j)

theorem mSubCong {m n : Nat} {X Y U V : QMat m n} (hxy : X ≈ₘ Y) (huv : U ≈ₘ V) :
    (X -ₘ U) ≈ₘ (Y -ₘ V) := by
  exact fun i j => qAddCong (hxy i j) (qNegCong (huv i j))

theorem mSubSubSwap {m n : Nat} (X A B : QMat m n) :
    ((X -ₘ A) -ₘ (X -ₘ B)) ≈ₘ (B -ₘ A) := by
  exact fun i j => qSubSubSwap _ _ _


theorem residual_iff      : Lock.residual_iff := by
  intro n n' m m' W W' S T Q Q' hWW
  let x : QMat m' n := W' ⬝ S
  let a : QMat m' n := T ⬝ dequant Q
  let b : QMat m' n := dequant Q' ⬝ S
  have hr1 : ((residual W' Q' ⬝ S) ≈ₘ (x -ₘ b)) := by
    calc
      (residual W' Q' ⬝ S) ≈ₘ ((W' ⬝ S) -ₘ (dequant Q' ⬝ S)) := mDistribRightSub W' (dequant Q') S
      _ ≈ₘ (x -ₘ b) := mRefl _
  have hr2 : ((T ⬝ residual W Q) ≈ₘ (x -ₘ a)) := by
    calc
      (T ⬝ residual W Q) ≈ₘ ((T ⬝ W) -ₘ (T ⬝ dequant Q)) := mDistribLeftSub T W (dequant Q)
      _ ≈ₘ (x -ₘ a) := mSubCong hWW (mRefl _)
  have hright : (((residual W' Q' ⬝ S) -ₘ (T ⬝ residual W Q)) ≈ₘ defect S T Q Q') := by
    calc
      ((residual W' Q' ⬝ S) -ₘ (T ⬝ residual W Q)) ≈ₘ ((x -ₘ b) -ₘ (x -ₘ a)) :=
        mSubCong hr1 hr2
      _ ≈ₘ (a -ₘ b) := mSubSubSwap x b a
      _ ≈ₘ defect S T Q Q' := mRefl _
  constructor
  · exact mSymm hright
  · constructor
    · intro hab
      have hdz : (defect S T Q Q') ≈ₘ Oq m' n := (mSubZeroIff _ _).2 hab
      have hrz : (((residual W' Q' ⬝ S) -ₘ (T ⬝ residual W Q)) ≈ₘ Oq m' n) :=
        mTrans hright hdz
      exact mSymm ((mSubZeroIff _ _).1 hrz)
    · intro hab
      have hrz : (((residual W' Q' ⬝ S) -ₘ (T ⬝ residual W Q)) ≈ₘ Oq m' n) :=
        (mSubZeroIff _ _).2 (mSymm hab)
      have hdz : (defect S T Q Q') ≈ₘ Oq m' n := mTrans (mSymm hright) hrz
      exact (mSubZeroIff _ _).1 hdz


abbrev zsum {n : Nat} (f : Ix n → ZPair) := sumI zo.zero zo.add n f

theorem liftSum {n : Nat} (f : Ix n → ZPair) :
    RatQ.ofZ (zsum f) ≈ᵣ qsum (fun i => RatQ.ofZ (f i)) := by
  induction n with
  | zero => exact qRefl _
  | succ n ih =>
      calc
        RatQ.ofZ (zsum f) ≈ᵣ (RatQ.ofZ (f .z)).add (RatQ.ofZ (zsum (fun i : Ix n => f (.s i)))) :=
          zLiftAdd _ _
        _ ≈ᵣ (RatQ.ofZ (f .z)).add (qsum (fun i : Ix n => RatQ.ofZ (f (.s i)))) :=
          qAddCong (qRefl _) (ih (fun i => f (.s i)))
        _ ≈ᵣ qsum (fun i => RatQ.ofZ (f i)) := qRefl _

theorem liftMulMat {m k n : Nat} (X : ZMat m k) (Y : ZMat k n) :
    liftZ (X ⬝ᶻ Y) ≈ₘ ((liftZ X) ⬝ (liftZ Y)) := by
  intro i j
  calc
    RatQ.ofZ (zsum (fun t : Ix k => (X i t).mul (Y t j)))
        ≈ᵣ qsum (fun t : Ix k => RatQ.ofZ ((X i t).mul (Y t j))) := liftSum _
    _ ≈ᵣ qsum (fun t : Ix k => ((RatQ.ofZ (X i t)).mul (RatQ.ofZ (Y t j)))) :=
      sumCong (fun t => zLiftMul _ _)
    _ ≈ᵣ ((liftZ X) ⬝ (liftZ Y)) i j := qRefl _

theorem mLiftCong {m n : Nat} {X Y : ZMat m n} (h : X ≈ᶻ Y) :
    liftZ X ≈ₘ liftZ Y := by
  exact fun i j => zLiftCong (h i j)

theorem mScaleCong {m n : Nat} {s t : RatQ} {X Y : QMat m n}
    (hs : s ≈ᵣ t) (hxy : X ≈ₘ Y) : sc s X ≈ₘ sc t Y := by
  exact fun i j => qMulCong hs (hxy i j)

theorem mMulScaleLeft {m k n : Nat} (s : RatQ) (X : QMat m k) (Y : QMat k n) :
    ((sc s X) ⬝ Y) ≈ₘ sc s (X ⬝ Y) := by
  intro i j
  calc
    qsum (fun t : Ix k => (s.mul (X i t)).mul (Y t j))
        ≈ᵣ qsum (fun t : Ix k => s.mul ((X i t).mul (Y t j))) :=
      sumCong (fun t => qMulAssoc _ _ _)
    _ ≈ᵣ s.mul (qsum (fun t : Ix k => (X i t).mul (Y t j))) := sumMul _ _
    _ ≈ᵣ (sc s (X ⬝ Y)) i j := qRefl _

theorem qMulLeftComm (a s b : RatQ) : (a.mul (s.mul b)) ≈ᵣ (s.mul (a.mul b)) := by
  calc
    (a.mul (s.mul b)) ≈ᵣ ((a.mul s).mul b) := qSymm (qMulAssoc a s b)
    _ ≈ᵣ ((s.mul a).mul b) := qMulCongRight (qMulComm a s) b
    _ ≈ᵣ (s.mul (a.mul b)) := qMulAssoc s a b

theorem mMulScaleRight {m k n : Nat} (s : RatQ) (X : QMat m k) (Y : QMat k n) :
    (X ⬝ (sc s Y)) ≈ₘ sc s (X ⬝ Y) := by
  intro i j
  calc
    qsum (fun t : Ix k => (X i t).mul (s.mul (Y t j)))
        ≈ᵣ qsum (fun t : Ix k => s.mul ((X i t).mul (Y t j))) :=
      sumCong (fun t => qMulLeftComm _ _ _)
    _ ≈ᵣ s.mul (qsum (fun t : Ix k => (X i t).mul (Y t j))) := sumMul _ _
    _ ≈ᵣ (sc s (X ⬝ Y)) i j := qRefl _

theorem mScaleZero {m n : Nat} (s : RatQ) : sc s (Oq m n) ≈ₘ Oq m n := by
  exact fun i j => qMulZero _


theorem integer_scale     : Lock.integer_scale := by
  constructor
  · intro n n' m m' S T Q Q' hs hq
    have hmain : ((liftZ T ⬝ dequant Q) ≈ₘ (dequant Q' ⬝ liftZ S)) := by
      calc
        (liftZ T ⬝ dequant Q) ≈ₘ sc Q.scale ((liftZ T) ⬝ (liftZ Q.q)) :=
          mMulScaleRight Q.scale (liftZ T) (liftZ Q.q)
        _ ≈ₘ sc Q.scale (liftZ (T ⬝ᶻ Q.q)) :=
          mScaleCong (qRefl _) (mSymm (liftMulMat T Q.q))
        _ ≈ₘ sc Q'.scale (liftZ (Q'.q ⬝ᶻ S)) :=
          mScaleCong hs (mLiftCong hq)
        _ ≈ₘ sc Q'.scale ((liftZ Q'.q) ⬝ (liftZ S)) :=
          mScaleCong (qRefl _) (liftMulMat Q'.q S)
        _ ≈ₘ (dequant Q' ⬝ liftZ S) := mSymm (mMulScaleLeft Q'.scale (liftZ Q'.q) (liftZ S))
    constructor
    · exact hmain
    · exact (mSubZeroIff _ _).2 hmain
  · intro m n r k Q B A U sD hAU
    have hz : (((sc sD (liftZ (B ⬝ᶻ A))) ⬝ U) ≈ₘ Oq m k) := by
      calc
        ((sc sD (liftZ (B ⬝ᶻ A))) ⬝ U) ≈ₘ sc sD ((liftZ (B ⬝ᶻ A)) ⬝ U) :=
          mMulScaleLeft sD (liftZ (B ⬝ᶻ A)) U
        _ ≈ₘ sc sD (((liftZ B) ⬝ (liftZ A)) ⬝ U) :=
          mScaleCong (qRefl _) (mMulCong (liftMulMat B A) (mRefl _))
        _ ≈ₘ sc sD ((liftZ B) ⬝ ((liftZ A) ⬝ U)) :=
          mScaleCong (qRefl _) (mAssoc (liftZ B) (liftZ A) U)
        _ ≈ₘ sc sD ((liftZ B) ⬝ Oq r k) :=
          mScaleCong (qRefl _) (mMulCong (mRefl _) hAU)
        _ ≈ₘ sc sD (Oq m k) :=
          mScaleCong (qRefl _) (mMulZeroRight (liftZ B))
        _ ≈ₘ Oq m k := mScaleZero sD
    calc
      ((dequant Q +ₘ sc sD (liftZ (B ⬝ᶻ A))) ⬝ U)
          ≈ₘ ((dequant Q ⬝ U) +ₘ ((sc sD (liftZ (B ⬝ᶻ A))) ⬝ U)) :=
        mDistribRight (dequant Q) (sc sD (liftZ (B ⬝ᶻ A))) U
      _ ≈ₘ ((dequant Q ⬝ U) +ₘ Oq m k) := mAddCong (mRefl _) hz
      _ ≈ₘ (dequant Q ⬝ U) := mAddZero _


theorem eyeSelect {n} (i : Ix n) (f : Ix n → RatQ) :
    qsum (fun j => (Iq n i j).mul (f j)) ≈ᵣ f i ∧
    qsum (fun j => (f j).mul (Iq n j i)) ≈ᵣ f i := by
  induction i with
  | @z n =>
      constructor
      · exact qTrans
          (qAddCong
            (qTrans (qMulComm (RatQ.whole 1) (f .z)) (qMulOne (f .z)))
            (qTrans
              (sumCong (fun j : Ix n =>
                qTrans (qMulComm (RatQ.whole 0) (f (.s j))) (qMulZero (f (.s j)))))
              sumZero))
          (qAddZero _)
      · exact qTrans
          (qAddCong
            (qMulOne (f .z))
            (qTrans
              (sumCong (fun j : Ix n => qMulZero (f (.s j))))
              sumZero))
          (qAddZero _)
  | @s n i ih =>
      constructor
      · exact qTrans
          (qAddCong
            (qTrans (qMulComm (RatQ.whole 0) (f .z)) (qMulZero (f .z)))
            (ih (fun j => f (.s j))).1)
          (qAddZeroLeft _)
      · exact qTrans
          (qAddCong
            (qMulZero (f .z))
            (ih (fun j => f (.s j))).2)
          (qAddZeroLeft _)

theorem mIdL {m n : Nat} (X : QMat m n) : (Iq m ⬝ X) ≈ₘ X := by
  exact fun i j => (eyeSelect i (fun k => X k j)).1

theorem mIdR {m n : Nat} (X : QMat m n) : (X ⬝ Iq n) ≈ₘ X := by
  exact fun i j => (eyeSelect j (X i)).2

theorem affine_chain      : Lock.affine_chain := by
  intro l n n' m m' c c' S T h
  induction h with
  | nil S =>
      exact ⟨⟨mTrans (mIdR S) (mSymm (mIdL S)), mMulZeroRight S⟩,
        fun _ => mRefl _⟩
  | @snoc l n n' h h' m m' c c' a a' S M T _ step ih =>
      exact ⟨affine_comp S M T _ _ _ _ ih.1 step,
        fun x => mTrans
          (affine_eval M T a a' step (run c x))
          (mAddCong (mMulCong (mRefl _) (ih.2 x)) (mRefl _))⟩


theorem lora_left_inverse : Lock.lora_left_inverse := by
  intro m r d k B L A U hLB
  constructor
  · intro hBAU
    calc
      (A ⬝ U) ≈ₘ (Iq r ⬝ (A ⬝ U)) := mSymm (mIdL (A ⬝ U))
      _ ≈ₘ ((L ⬝ B) ⬝ (A ⬝ U)) := mMulCong (mSymm hLB) (mRefl _)
      _ ≈ₘ (L ⬝ (B ⬝ (A ⬝ U))) := mAssoc L B (A ⬝ U)
      _ ≈ₘ (L ⬝ ((B ⬝ A) ⬝ U)) :=
        mMulCong (mRefl _) (mSymm (mAssoc B A U))
      _ ≈ₘ (L ⬝ Oq m k) := mMulCong (mRefl _) hBAU
      _ ≈ₘ Oq r k := mMulZeroRight L
  · intro hAU
    exact (lora_span (Oq m d) B A U hAU).1

theorem projector_compile : Lock.projector_compile := by
  intro m m' d d' r k A P U B W W' S T hPU
  have h0 : ((Iq d -ₘ P) ⬝ U) ≈ₘ Oq d k := by
    exact mTrans (mDistribRightSub (Iq d) P U)
      ((mSubZeroIff (Iq d ⬝ U) (P ⬝ U)).2
        (mTrans (mIdL U) (mSymm hPU)))
  have hA : (compileA A P ⬝ U) ≈ₘ Oq r k := by
    calc
      (compileA A P ⬝ U) ≈ₘ (A ⬝ ((Iq d -ₘ P) ⬝ U)) :=
        mAssoc A (Iq d -ₘ P) U
      _ ≈ₘ (A ⬝ Oq d k) := mMulCong (mRefl _) h0
      _ ≈ₘ Oq r k := mMulZeroRight A
  have hB : (((B ⬝ compileA A P) ⬝ U) ≈ₘ Oq m k) :=
    (lora_span W B (compileA A P) U hA).1
  exact ⟨hA, hB, fun hbase => by
    calc
      ((T ⬝ (W +ₘ (B ⬝ compileA A P))) ⬝ U)
          ≈ₘ (T ⬝ ((W +ₘ (B ⬝ compileA A P)) ⬝ U)) :=
        mAssoc T (W +ₘ (B ⬝ compileA A P)) U
      _ ≈ₘ (T ⬝ ((W ⬝ U) +ₘ ((B ⬝ compileA A P) ⬝ U))) :=
        mMulCong (mRefl _) (mDistribRight W (B ⬝ compileA A P) U)
      _ ≈ₘ (T ⬝ ((W ⬝ U) +ₘ Oq m k)) :=
        mMulCong (mRefl _) (mAddCong (mRefl _) hB)
      _ ≈ₘ (T ⬝ (W ⬝ U)) :=
        mMulCong (mRefl _) (mAddZero (W ⬝ U))
      _ ≈ₘ ((T ⬝ W) ⬝ U) := mSymm (mAssoc T W U)
      _ ≈ₘ ((W' ⬝ S) ⬝ U) := hbase⟩


theorem sumSingle {n} (i : Ix n) (f : Ix n → RatQ)
    (off : ∀ j, j ≠ i → f j ≈ᵣ qo.zero) : qsum f ≈ᵣ f i := by
  induction i with
  | @z n =>
      exact qTrans
        (qAddCong (qRefl _)
          (qTrans
            (sumCong (fun j : Ix n =>
              off (.s j) (fun he => Nat.noConfusion (congrArg ixRank he))))
            sumZero))
        (qAddZero _)
  | @s n i ih =>
      exact qTrans
        (qAddCong
          (off .z (fun he => Nat.noConfusion (congrArg ixRank he)))
          (ih (fun j => f (.s j))
            (fun j hne => off (.s j)
              (fun he => hne (congrArg (FourBit.consI i (fun x => x)) he)))))
        (qAddZeroLeft _)

theorem sumMRight {K m d p : Nat} (F : Ix K → QMat m d) (V : QMat d p) :
    (sumM F ⬝ V) ≈ₘ sumM (fun j => F j ⬝ V) := by
  intro u v
  calc
    qsum (fun t : Ix d => (sumI qo.zero qo.add K (fun j => F j u t)).mul (V t v))
        ≈ᵣ qsum (fun t : Ix d => qsum (fun j : Ix K => (F j u t).mul (V t v))) :=
      sumCong (fun t => qSymm (mulSum (fun j : Ix K => F j u t) (V t v)))
    _ ≈ᵣ qsum (fun j : Ix K => qsum (fun t : Ix d => (F j u t).mul (V t v))) :=
      sumSwap (fun t j => (F j u t).mul (V t v))
    _ ≈ᵣ qsum (fun j : Ix K => (F j ⬝ V) u v) := qRefl _

theorem multitask         : Lock.multitask := by
  intro K d m k r U B A hg hz i
  let F : Ix K → QMat m d := fun j => (B j ⬝ A j) ⬝ tr (U j)
  let G : Ix K → QMat m (k i) := fun j => F j ⬝ U i
  have good : ∀ j, G j ≈ₘ ((B j ⬝ A j) ⬝ (tr (U j) ⬝ U i)) := by
    intro j
    exact mAssoc (B j ⬝ A j) (tr (U j)) (U i)
  have diag : G i ≈ₘ (B i ⬝ A i) := by
    calc
      G i ≈ₘ ((B i ⬝ A i) ⬝ (tr (U i) ⬝ U i)) := good i
      _ ≈ₘ ((B i ⬝ A i) ⬝ Iq (k i)) := mMulCong (mRefl _) (hg i)
      _ ≈ₘ (B i ⬝ A i) := mIdR _
  calc
    (sumM F ⬝ U i) ≈ₘ sumM G := sumMRight F (U i)
    _ ≈ₘ (B i ⬝ A i) := by
      intro u v
      exact qTrans
        (sumSingle i (fun j => G j u v) (fun j hne => by
          have hzero : G j ≈ₘ Oq m (k i) := by
            calc
              G j ≈ₘ ((B j ⬝ A j) ⬝ (tr (U j) ⬝ U i)) := good j
              _ ≈ₘ ((B j ⬝ A j) ⬝ Oq (k j) (k i)) :=
                mMulCong (mRefl _) (hz j i hne)
              _ ≈ₘ Oq m (k i) := mMulZeroRight _
          exact hzero u v))
        (diag u v)


theorem sumNN {n} {f : Ix n → RatQ} (hf : ∀ i, qNN (f i)) : qNN (qsum f) := by
  induction n with
  | zero => exact Nat.le.refl
  | succ n ih =>
      exact qNNAdd (hf .z) (ih (fun i => hf (.s i)))

theorem sumPosAt {n} (f : Ix n → RatQ) (hn : ∀ i, qNN (f i))
    (i : Ix n) (hp : RatQ.pos (f i)) : RatQ.pos (qsum f) := by
  induction i with
  | @z n =>
      exact qPosAddNN hp (sumNN (fun j => hn (.s j)))
  | @s n i ih =>
      exact qNNAddPos (hn .z)
        (ih (fun j => f (.s j)) (fun j => hn (.s j)) hp)

theorem frobCong {m n : Nat} {X Y : QMat m n} (h : X ≈ₘ Y) :
    frobSq X ≈ᵣ frobSq Y := by
  exact sumCong (fun i => sumCong (fun j => qMulCong (h i j) (h i j)))

theorem negSq (a : RatQ) : (a.neg.mul a.neg) ≈ᵣ (a.mul a) := by
  calc
    (a.neg.mul a.neg) ≈ᵣ ((a.mul a.neg).neg) := qNegMul a a.neg
    _ ≈ᵣ (((a.mul a).neg).neg) := qNegCong (qMulNegRight a a)
    _ ≈ᵣ (a.mul a) := qNegNeg _

theorem frobNeg {m n : Nat} (X : QMat m n) :
    frobSq (fun i j => (X i j).neg) ≈ᵣ frobSq X := by
  exact sumCong (fun i => sumCong (fun j => negSq (X i j)))

def ixEvery : (n : Nat) → (Ix n → Prop) → Prop
  | 0, _ => True
  | n+1, P => P .z ∧ ixEvery n (fun j => P (.s j))

theorem ixEveryAt {n} {P : Ix n → Prop} (h : ixEvery n P) (i : Ix n) : P i := by
  induction i with
  | z => exact h.1
  | s i ih => exact ih h.2

theorem entries {m n} {P : Ix m → Ix n → Prop}
    (h : ixEvery m (fun i => ixEvery n (P i))) : ∀ i j, P i j := by
  exact fun i j => ixEveryAt (ixEveryAt h i) j

theorem trMul {m k n : Nat} (X : QMat m k) (Y : QMat k n) :
    tr (X ⬝ Y) ≈ₘ (tr Y ⬝ tr X) := by
  exact fun i j => sumCong (fun t => qMulComm _ _)

theorem frobTr {m n : Nat} (X : QMat m n) : frobSq X ≈ᵣ frobSq (tr X) := by
  exact sumSwap (fun i j => (X i j).mul (X i j))

theorem gramLeftMul {m m' n : Nat} (T : QMat m' m) (X : QMat m n)
    (hT : (tr T ⬝ T) ≈ₘ Iq m) :
    (tr (T ⬝ X) ⬝ (T ⬝ X)) ≈ₘ (tr X ⬝ X) := by
  calc
    (tr (T ⬝ X) ⬝ (T ⬝ X)) ≈ₘ ((tr X ⬝ tr T) ⬝ (T ⬝ X)) :=
      mMulCong (trMul T X) (mRefl _)
    _ ≈ₘ (tr X ⬝ (tr T ⬝ (T ⬝ X))) := mAssoc (tr X) (tr T) (T ⬝ X)
    _ ≈ₘ (tr X ⬝ ((tr T ⬝ T) ⬝ X)) :=
      mMulCong (mRefl _) (mSymm (mAssoc (tr T) T X))
    _ ≈ₘ (tr X ⬝ (Iq m ⬝ X)) := mMulCong (mRefl _) (mMulCong hT (mRefl _))
    _ ≈ₘ (tr X ⬝ X) := mMulCong (mRefl _) (mIdL X)

theorem frobIsoL {m m' n : Nat} (T : QMat m' m) (X : QMat m n)
    (hT : (tr T ⬝ T) ≈ₘ Iq m) :
    frobSq (T ⬝ X) ≈ᵣ frobSq X := by
  calc
    frobSq (T ⬝ X) ≈ᵣ frobSq (tr (T ⬝ X)) := frobTr (T ⬝ X)
    _ ≈ᵣ qsum (fun j : Ix n => (tr (T ⬝ X) ⬝ (T ⬝ X)) j j) := qRefl _
    _ ≈ᵣ qsum (fun j : Ix n => (tr X ⬝ X) j j) :=
      sumCong (fun j => gramLeftMul T X hT j j)
    _ ≈ᵣ frobSq (tr X) := qRefl _
    _ ≈ᵣ frobSq X := qSymm (frobTr X)

theorem frobIsoR {m n n' : Nat} (X : QMat m n') (S : QMat n' n)
    (hS : (S ⬝ tr S) ≈ₘ Iq n') :
    frobSq (X ⬝ S) ≈ᵣ frobSq X := by
  calc
    frobSq (X ⬝ S) ≈ᵣ frobSq (tr (X ⬝ S)) := frobTr (X ⬝ S)
    _ ≈ᵣ frobSq (tr S ⬝ tr X) := frobCong (trMul X S)
    _ ≈ᵣ frobSq (tr X) := frobIsoL (tr S) (tr X) hS
    _ ≈ᵣ frobSq X := qSymm (frobTr X)

theorem frobNN {m n : Nat} (X : QMat m n) : qNN (frobSq X) := by
  exact sumNN (fun i => sumNN (fun j => qSquareNN _))


theorem expandSq (a b : RatQ) :
    ((a.add b).mul (a.add b)) ≈ᵣ
      (((a.mul a).add (b.mul b)).add ((a.mul b).add (b.mul a))) := by
  calc
    ((a.add b).mul (a.add b)) ≈ᵣ
        ((a.mul (a.add b)).add (b.mul (a.add b))) :=
      qDistribRight a b (a.add b)
    _ ≈ᵣ (((a.mul a).add (a.mul b)).add ((b.mul b).add (b.mul a))) :=
      qAddCong (qDistrib a a b)
        (qTrans (qDistrib b a b) (qAddComm (b.mul a) (b.mul b)))
    _ ≈ᵣ (((a.mul a).add (b.mul b)).add ((a.mul b).add (b.mul a))) :=
      qAddSwap (a.mul a) (a.mul b) (b.mul b) (b.mul a)

theorem expandSubSq (a b : RatQ) :
    ((a.sub b).mul (a.sub b)) ≈ᵣ
      (((a.mul a).add (b.mul b)).sub ((a.mul b).add (b.mul a))) := by
  have hcross :
      ((a.mul b.neg).add ((b.neg).mul a)) ≈ᵣ
        (((a.mul b).add (b.mul a)).neg) := by
    exact qTrans
      (qAddCong (qMulNegRight a b) (qNegMul b a))
      (qSymm (qNegAdd (a.mul b) (b.mul a)))
  calc
    ((a.sub b).mul (a.sub b)) ≈ᵣ
        (((a.mul a).add ((b.neg).mul (b.neg))).add
          ((a.mul b.neg).add ((b.neg).mul a))) :=
      expandSq a b.neg
    _ ≈ᵣ (((a.mul a).add (b.mul b)).add
        (((a.mul b).add (b.mul a)).neg)) :=
      qAddCong (qAddCongLeft (negSq b) (a.mul a)) hcross
    _ ≈ᵣ (((a.mul a).add (b.mul b)).sub ((a.mul b).add (b.mul a))) := qRefl _

theorem qSubAddPair (u v : RatQ) :
    ((u.sub v).add (u.add v)) ≈ᵣ (u.add u) := by
  calc
    ((u.sub v).add (u.add v)) ≈ᵣ ((u.add u).add ((v.neg).add v)) :=
      qAddSwap u v.neg u v
    _ ≈ᵣ ((u.add u).add (RatQ.whole 0)) :=
      qAddCong (qRefl _) (qNegAddCancel v)
    _ ≈ᵣ (u.add u) := qAddZero _

theorem twiceRat (a : RatQ) : ((RatQ.whole 2).mul a) ≈ᵣ (a.add a) := by
  have hone : ((RatQ.whole 1).mul a) ≈ᵣ a :=
    qTrans (qMulComm (RatQ.whole 1) a) (qMulOne a)
  calc
    ((RatQ.whole 2).mul a) ≈ᵣ
        ((((RatQ.whole 1).add (RatQ.whole 1))).mul a) := qRefl _
    _ ≈ᵣ (((RatQ.whole 1).mul a).add ((RatQ.whole 1).mul a)) :=
      qDistribRight (RatQ.whole 1) (RatQ.whole 1) a
    _ ≈ᵣ (a.add a) := qAddCong hone hone

theorem qPar (a b : RatQ) :
    (((a.sub b).mul (a.sub b)).add ((a.add b).mul (a.add b))) ≈ᵣ
      (((RatQ.whole 2).mul (a.mul a)).add ((RatQ.whole 2).mul (b.mul b))) := by
  calc
    (((a.sub b).mul (a.sub b)).add ((a.add b).mul (a.add b))) ≈ᵣ
        ((((a.mul a).add (b.mul b)).sub ((a.mul b).add (b.mul a))).add
          (((a.mul a).add (b.mul b)).add ((a.mul b).add (b.mul a)))) :=
      qAddCong (expandSubSq a b) (expandSq a b)
    _ ≈ᵣ (((a.mul a).add (b.mul b)).add ((a.mul a).add (b.mul b))) :=
      qSubAddPair ((a.mul a).add (b.mul b)) ((a.mul b).add (b.mul a))
    _ ≈ᵣ (((a.mul a).add (a.mul a)).add ((b.mul b).add (b.mul b))) :=
      qAddSwap (a.mul a) (b.mul b) (a.mul a) (b.mul b)
    _ ≈ᵣ (((RatQ.whole 2).mul (a.mul a)).add ((RatQ.whole 2).mul (b.mul b))) :=
      qAddCong (qSymm (twiceRat (a.mul a))) (qSymm (twiceRat (b.mul b)))

theorem sum2Add {m n : Nat} (F G : Ix m → Ix n → RatQ) :
    qsum (fun i => qsum (fun j => (F i j).add (G i j))) ≈ᵣ
      (qsum (fun i => qsum (fun j => F i j))).add
        (qsum (fun i => qsum (fun j => G i j))) := by
  exact qTrans
    (sumCong (fun i => sumAdd (fun j => F i j) (fun j => G i j)))
    (sumAdd (fun i => qsum (fun j => F i j)) (fun i => qsum (fun j => G i j)))

theorem sum2Mul {m n : Nat} (s : RatQ) (F : Ix m → Ix n → RatQ) :
    qsum (fun i => qsum (fun j => s.mul (F i j))) ≈ᵣ
      s.mul (qsum (fun i => qsum (fun j => F i j))) := by
  exact qTrans
    (sumCong (fun i => sumMul s (fun j => F i j)))
    (sumMul s (fun i => qsum (fun j => F i j)))

theorem frobPar {m n : Nat} (X Y : QMat m n) :
    (frobSq (X -ₘ Y)).add (frobSq (X +ₘ Y)) ≈ᵣ
      ((RatQ.whole 2).mul (frobSq X)).add ((RatQ.whole 2).mul (frobSq Y)) := by
  calc
    (frobSq (X -ₘ Y)).add (frobSq (X +ₘ Y)) ≈ᵣ
        qsum (fun i => qsum (fun j =>
          (((X i j).sub (Y i j)).mul ((X i j).sub (Y i j))).add
          (((X i j).add (Y i j)).mul ((X i j).add (Y i j))))) :=
      qSymm (sum2Add
        (fun i j => ((X i j).sub (Y i j)).mul ((X i j).sub (Y i j)))
        (fun i j => ((X i j).add (Y i j)).mul ((X i j).add (Y i j))))
    _ ≈ᵣ qsum (fun i => qsum (fun j =>
        (((RatQ.whole 2).mul ((X i j).mul (X i j))).add
          ((RatQ.whole 2).mul ((Y i j).mul (Y i j)))))) :=
      sumCong (fun i => sumCong (fun j => qPar (X i j) (Y i j)))
    _ ≈ᵣ (qsum (fun i => qsum (fun j =>
          (RatQ.whole 2).mul ((X i j).mul (X i j))))).add
        (qsum (fun i => qsum (fun j =>
          (RatQ.whole 2).mul ((Y i j).mul (Y i j))))) :=
      sum2Add
        (fun i j => (RatQ.whole 2).mul ((X i j).mul (X i j)))
        (fun i j => (RatQ.whole 2).mul ((Y i j).mul (Y i j)))
    _ ≈ᵣ ((RatQ.whole 2).mul (frobSq X)).add ((RatQ.whole 2).mul (frobSq Y)) :=
      qAddCong
        (sum2Mul (RatQ.whole 2) (fun i j => (X i j).mul (X i j)))
        (sum2Mul (RatQ.whole 2) (fun i j => (Y i j).mul (Y i j)))


theorem nnTransfer {a b : RatQ} (h : a ≈ᵣ b) (ha : qNN a) : qNN b := by
  cases Nat.lt_or_ge b.num.p b.num.n with
  | inl hb =>
      have hle : a.num.n*b.den ≤ a.num.p*b.den :=
        Nat.mul_le_mul_right b.den ha
      have hlt1 : b.num.p*a.den < b.num.n*a.den :=
        Nat.mul_lt_mul_of_pos_right hb (Nat.succ_pos a.predDen)
      have hlt : b.num.p*a.den + a.num.n*b.den <
          a.num.p*b.den + b.num.n*a.den := by
        have hlt2 : a.num.n*b.den + b.num.p*a.den <
            a.num.p*b.den + b.num.n*a.den :=
          Nat.add_lt_add_of_le_of_lt hle hlt1
        rw [Nat.add_comm (a.num.n*b.den) (b.num.p*a.den)] at hlt2
        exact hlt2
      have heq : a.num.p*b.den + b.num.n*a.den =
          b.num.p*a.den + a.num.n*b.den := h
      rw [heq] at hlt
      exact False.elim ((Nat.lt_irrefl _) hlt)
  | inr hb => exact hb

theorem leOfGap {x z b : RatQ} (h : (x.add z) ≈ᵣ b) (hz : qNN z) :
    RatQ.le x b := by
  have hbz : (b.sub x) ≈ᵣ z := by
    calc
      (b.sub x) ≈ᵣ ((x.add z).add x.neg) :=
        qSymm (qAddCongRight h x.neg)
      _ ≈ᵣ ((z.add x).add x.neg) := qAddCongRight (qAddComm x z) x.neg
      _ ≈ᵣ (z.add (x.add x.neg)) := qAddAssoc z x x.neg
      _ ≈ᵣ (z.add (RatQ.whole 0)) := qAddCongLeft (qAddNeg x) z
      _ ≈ᵣ z := qAddZero z
  exact qLEofDiff (nnTransfer (qSymm hbz) hz)

theorem frobenius_bound   : Lock.frobenius_bound := by
  intro n n' m m' W W' S T Q Q' hWW hT hS
  let X : QMat m' n := residual W' Q' ⬝ S
  let Y : QMat m' n := T ⬝ residual W Q
  have hdef : defect S T Q Q' ≈ₘ X -ₘ Y :=
    (residual_iff W W' S T Q Q' hWW).1
  have hfd : frobSq (defect S T Q Q') ≈ᵣ frobSq (X -ₘ Y) := frobCong hdef
  have hp0 : (frobSq (defect S T Q Q')).add (frobSq (X +ₘ Y)) ≈ᵣ
      ((RatQ.whole 2).mul (frobSq X)).add ((RatQ.whole 2).mul (frobSq Y)) := by
    exact qTrans (qAddCong hfd (qRefl _)) (frobPar X Y)
  have hx : frobSq X ≈ᵣ frobSq (residual W' Q') :=
    frobIsoR (residual W' Q') S hS
  have hy : frobSq Y ≈ᵣ frobSq (residual W Q) :=
    frobIsoL T (residual W Q) hT
  have hp1 : (frobSq (defect S T Q Q')).add (frobSq (X +ₘ Y)) ≈ᵣ
      ((RatQ.whole 2).mul (frobSq (residual W' Q'))).add
        ((RatQ.whole 2).mul (frobSq (residual W Q))) := by
    exact qTrans hp0
      (qAddCong
        (qMulCong (qRefl (RatQ.whole 2)) hx)
        (qMulCong (qRefl (RatQ.whole 2)) hy))
  have hp : (frobSq (defect S T Q Q')).add (frobSq (X +ₘ Y)) ≈ᵣ
      ((RatQ.whole 2).mul (frobSq (residual W Q))).add
        ((RatQ.whole 2).mul (frobSq (residual W' Q'))) := by
    exact qTrans hp1 (qAddComm _ _)
  exact leOfGap hp (frobNN (X +ₘ Y))

theorem natEqOr (a b : Nat) : a = b ∨ a ≠ b := by
  induction a generalizing b with
  | zero =>
      cases b with
      | zero => exact Or.inl rfl
      | succ b => exact Or.inr (fun h => Nat.noConfusion h)
  | succ a ih =>
      cases b with
      | zero => exact Or.inr (fun h => Nat.noConfusion h)
      | succ b =>
          cases ih b with
          | inl h => exact Or.inl (congrArg Nat.succ h)
          | inr h => exact Or.inr (fun he => h (Nat.succ.inj he))

theorem zScanRow {n} (g : Ix n → ZPair) :
    (∃ j, (g j).n ≠ (g j).p) ∨ ixEvery n (fun j => (g j).n = (g j).p) := by
  induction n with
  | zero =>
      exact Or.inr True.intro
  | succ n ih =>
      cases natEqOr (g .z).n (g .z).p with
      | inr hz =>
          exact Or.inl ⟨.z, hz⟩
      | inl hz =>
          cases ih (fun j => g (.s j)) with
          | inl h =>
              cases h with
              | intro j hj => exact Or.inl ⟨.s j, hj⟩
          | inr ht =>
              exact Or.inr ⟨hz, ht⟩

theorem zScanMat {m n} (v : ZMat m n) :
    (∃ i j, (v i j).n ≠ (v i j).p) ∨
    ixEvery m (fun i => ixEvery n (fun j => (v i j).n = (v i j).p)) := by
  induction m with
  | zero =>
      exact Or.inr True.intro
  | succ m ih =>
      cases zScanRow (v .z) with
      | inl h =>
          cases h with
          | intro j hj => exact Or.inl ⟨.z, j, hj⟩
      | inr hz =>
          cases ih (fun i j => v (.s i) j) with
          | inl h =>
              cases h with
              | intro i hi =>
                  cases hi with
                  | intro j hij => exact Or.inl ⟨.s i, j, hij⟩
          | inr ht =>
              exact Or.inr ⟨hz, ht⟩

theorem zNonzeroEntry {d} (v : ZVec d) (hn : ¬ (v ≈ᶻ Oz d 1)) :
    ∃ i j, (v i j).n ≠ (v i j).p := by
  cases zScanMat v with
  | inl h => exact h
  | inr hz =>
      exact False.elim (hn (fun i j => by
        change (v i j).p + 0 = 0 + (v i j).n
        rw [Nat.zero_add]
        exact (entries hz i j).symm))

theorem liftPos {d} (v : ZVec d) (hn : ¬ (v ≈ᶻ Oz d 1)) :
    RatQ.pos (normSq (liftZ v)) := by
  cases zNonzeroEntry v hn with
  | intro i hi =>
      cases hi with
      | intro j hij =>
          let sqrow : Ix 1 → RatQ := fun u =>
            (liftZ v i u).mul (liftZ v i u)
          have hprow : RatQ.pos (qsum sqrow) := by
            exact sumPosAt sqrow (fun u => qSquareNN _) j (qSquarePos hij)
          exact sumPosAt
            (fun r => qsum (fun u => (liftZ v r u).mul (liftZ v r u)))
            (fun r => sumNN (fun u => qSquareNN _))
            i hprow

theorem bottleneck        : Lock.bottleneck := by
  intro d h H D v hnz kernel
  have hH : (dequant H ⬝ liftZ v) ≈ₘ Oq h 1 := by
    calc
      (dequant H ⬝ liftZ v) ≈ₘ sc H.scale ((liftZ H.q) ⬝ (liftZ v)) :=
        mMulScaleLeft H.scale (liftZ H.q) (liftZ v)
      _ ≈ₘ sc H.scale (liftZ (H.q ⬝ᶻ v)) :=
        mScaleCong (qRefl _) (mSymm (liftMulMat H.q v))
      _ ≈ₘ sc H.scale (liftZ (Oz h 1)) :=
        mScaleCong (qRefl _) (mLiftCong kernel)
      _ ≈ₘ sc H.scale (Oq h 1) := mRefl _
      _ ≈ₘ Oq h 1 := mScaleZero H.scale
  have hr : roundErr D H v ≈ₘ (fun i j => ((liftZ v) i j).neg) := by
    calc
      roundErr D H v ≈ₘ (((D ⬝ dequant H) ⬝ liftZ v) -ₘ (Iq d ⬝ liftZ v)) :=
        mDistribRightSub (D ⬝ dequant H) (Iq d) (liftZ v)
      _ ≈ₘ ((D ⬝ (dequant H ⬝ liftZ v)) -ₘ (Iq d ⬝ liftZ v)) :=
        mSubCong (mAssoc D (dequant H) (liftZ v)) (mRefl _)
      _ ≈ₘ ((D ⬝ Oq h 1) -ₘ (Iq d ⬝ liftZ v)) :=
        mSubCong (mMulCong (mRefl _) hH) (mRefl _)
      _ ≈ₘ (Oq d 1 -ₘ (Iq d ⬝ liftZ v)) :=
        mSubCong (mMulZeroRight D) (mRefl _)
      _ ≈ₘ (Oq d 1 -ₘ liftZ v) :=
        mSubCong (mRefl _) (mIdL (liftZ v))
      _ ≈ₘ (fun i j => ((liftZ v) i j).neg) :=
        fun i j => qAddZeroLeft _
  exact ⟨qTrans (frobCong hr) (frobNeg (liftZ v)), liftPos v hnz⟩



open FourBit

theorem witness4          : Lock.witness4 := by
  have hW : Grid4 W := by
    apply entries
    repeat' first | exact True.intro | exact Nat.le_of_ble_eq_true rfl | rfl | constructor
  have hWp : Grid4 Wp := by
    apply entries
    repeat' first | exact True.intro | exact Nat.le_of_ble_eq_true rfl | rfl | constructor
  have hA : Grid4 A := by
    apply entries
    repeat' first | exact True.intro | exact Nat.le_of_ble_eq_true rfl | rfl | constructor
  have hB : Grid4 B := by
    apply entries
    repeat' first | exact True.intro | exact Nat.le_of_ble_eq_true rfl | rfl | constructor
  have hAp : Grid4 Ap := by
    apply entries
    repeat' first | exact True.intro | exact Nat.le_of_ble_eq_true rfl | rfl | constructor
  have hBp : Grid4 Bp := by
    apply entries
    repeat' first | exact True.intro | exact Nat.le_of_ble_eq_true rfl | rfl | constructor
  have hdW : Grid4 dW := by
    apply entries
    repeat' first | exact True.intro | exact Nat.le_of_ble_eq_true rfl | rfl | constructor
  have hdWp : Grid4 dWp := by
    apply entries
    repeat' first | exact True.intro | exact Nat.le_of_ble_eq_true rfl | rfl | constructor
  have henc : Grid4 enc := by
    apply entries
    repeat' first | exact True.intro | exact Nat.le_of_ble_eq_true rfl | rfl | constructor
  have hU : Grid4 U := by
    apply entries
    repeat' first | exact True.intro | exact Nat.le_of_ble_eq_true rfl | rfl | constructor
  have hV : Grid4 V := by
    apply entries
    repeat' first | exact True.intro | exact Nat.le_of_ble_eq_true rfl | rfl | constructor
  have hS : Grid4 S := by
    apply entries
    repeat' first | exact True.intro | exact Nat.le_of_ble_eq_true rfl | rfl | constructor
  have hT : Grid4 T := by
    apply entries
    repeat' first | exact True.intro | exact Nat.le_of_ble_eq_true rfl | rfl | constructor
  have hv : Grid4 v := by
    apply entries
    repeat' first | exact True.intro | exact Nat.le_of_ble_eq_true rfl | rfl | constructor
  have hUV : ((tr (liftZ U) ⬝ liftZ V) ≈ₘ Oq 2 2) := by
    intro i j
    revert i j
    apply entries
    repeat' first | exact True.intro | exact Nat.le_of_ble_eq_true rfl | rfl | constructor
  have hUU : ((tr (liftZ U) ⬝ liftZ U) ≈ₘ sc (RatQ.whole 2) (Iq 2)) := by
    intro i j
    revert i j
    apply entries
    repeat' first | exact True.intro | exact Nat.le_of_ble_eq_true rfl | rfl | constructor
  have hVV : ((tr (liftZ V) ⬝ liftZ V) ≈ₘ sc (RatQ.whole 2) (Iq 2)) := by
    intro i j
    revert i j
    apply entries
    repeat' first | exact True.intro | exact Nat.le_of_ble_eq_true rfl | rfl | constructor
  have hdU : ((dequant delta ⬝ liftZ U) ≈ₘ Oq 2 2) := by
    intro i j
    revert i j
    apply entries
    repeat' first | exact True.intro | exact Nat.le_of_ble_eq_true rfl | rfl | constructor
  have hfrob : frobSq (dequant delta ⬝ liftZ V) ≈ᵣ RatQ.frac 25 3 := by
    rfl
  have hfpos : RatQ.pos (frobSq (dequant delta ⬝ liftZ V)) := by
    exact Nat.le_of_ble_eq_true rfl
  have hlinear : ((liftZ T ⬝ (dequant base +ₘ dequant delta)) ≈ₘ
      ((dequant baseP +ₘ dequant deltaP) ⬝ liftZ S)) := by
    intro i j
    revert i j
    apply entries
    repeat' first | exact True.intro | exact Nat.le_of_ble_eq_true rfl | rfl | constructor
  have hhub : ((dequant hub ⬝ dec) ≈ₘ Iq 2) := by
    intro i j
    revert i j
    apply entries
    repeat' first | exact True.intro | exact Nat.le_of_ble_eq_true rfl | rfl | constructor
  have hkernel : ((enc ⬝ᶻ v) ≈ᶻ Oz 2 1) := by
    intro i j
    revert i j
    apply entries
    repeat' first | exact True.intro | exact Nat.le_of_ble_eq_true rfl | rfl | constructor
  have hround : normSq (roundErr dec hub v) ≈ᵣ RatQ.whole 10 := by
    rfl
  have hrpos : RatQ.pos (normSq (roundErr dec hub v)) := by
    exact Nat.le_of_ble_eq_true rfl
  exact ⟨⟨hW, hWp, hA, hB, hAp, hBp, hdW, hdWp, henc, hU, hV, hS, hT, hv⟩,
    hUV, hUU, hVV, hdU, hfrob, hfpos, hlinear, hhub, hkernel, hround, hrpos⟩

end WeightSpaceHolonomy
