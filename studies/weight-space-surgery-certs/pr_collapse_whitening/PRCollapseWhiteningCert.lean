set_option maxRecDepth 10000
-- nat ring basics
theorem nadd_mul (a b c : Nat) : (a+b)*c = a*c+b*c := by
  induction c with
  | zero => rfl
  | succ c ih =>
      rw [Nat.mul_succ, Nat.mul_succ, Nat.mul_succ, ih]
      rw [Nat.add_assoc (a*c) (b*c) (a+b)]
      rw [Nat.add_comm (b*c) (a+b)]
      rw [Nat.add_assoc a b (b*c)]
      rw [Nat.add_comm b (b*c)]
      rw [← Nat.add_assoc (a*c) a ((b*c)+b)]
theorem nmul_assoc (a b c : Nat) : (a*b)*c = a*(b*c) := by
  induction a with
  | zero => rw [Nat.zero_mul, Nat.zero_mul, Nat.zero_mul]
  | succ a ih =>
      rw [Nat.succ_mul, Nat.succ_mul, nadd_mul, ih]
theorem nmul_left_comm (a b c:Nat): a*(b*c)=b*(a*c) := by
  rw [← nmul_assoc a b c, Nat.mul_comm a b, nmul_assoc b a c]
theorem nmul_right_comm (a b c:Nat): (a*b)*c=(a*c)*b := by
  rw [nmul_assoc a b c, nmul_assoc a c b, Nat.mul_comm b c]

namespace NPoly

def vinsert (x : Nat) : List Nat → List Nat
  | [] => [x]
  | y::ys => if x ≤ y then x::y::ys else y::vinsert x ys

def vsort : List Nat → List Nat
  | [] => []
  | x::xs => vinsert x (vsort xs)

def evalMono (ρ : Nat → Nat) : List Nat → Nat
  | [] => 1
  | x::xs => ρ x * evalMono ρ xs

theorem vinsert_eval (ρ : Nat → Nat) (x : Nat) (xs : List Nat) :
    evalMono ρ (vinsert x xs) = ρ x * evalMono ρ xs := by
  induction xs with
  | nil => rfl
  | cons y ys ih =>
      unfold vinsert
      split
      · rfl
      · -- y :: insert
        change ρ y * evalMono ρ (vinsert x ys) = ρ x * (ρ y * evalMono ρ ys)
        rw [ih]
        rw [← nmul_assoc (ρ y) (ρ x) (evalMono ρ ys)]
        rw [Nat.mul_comm (ρ y) (ρ x)]
        rw [nmul_assoc (ρ x) (ρ y) (evalMono ρ ys)]

theorem vsort_eval (ρ : Nat → Nat) (xs : List Nat) :
    evalMono ρ (vsort xs) = evalMono ρ xs := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
      change evalMono ρ (vinsert x (vsort xs)) = ρ x * evalMono ρ xs
      rw [vinsert_eval, ih]

theorem evalMono_append (ρ) (xs ys : List Nat) :
    evalMono ρ (xs ++ ys) = evalMono ρ xs * evalMono ρ ys := by
  induction xs with
  | nil =>
      exact (Nat.one_mul (evalMono ρ ys)).symm
  | cons x xs ih =>
      change ρ x * evalMono ρ (xs ++ ys) = (ρ x * evalMono ρ xs) * evalMono ρ ys
      rw [ih, nmul_assoc]

def lexLe : List Nat → List Nat → Bool
  | [], _ => true
  | _::_, [] => false
  | x::xs, y::ys =>
      if x < y then true
      else if y < x then false
      else lexLe xs ys

def pinsert (m : List Nat) : List (List Nat) → List (List Nat)
  | [] => [m]
  | n::ns => if lexLe m n then m::n::ns else n::pinsert m ns

def psort : List (List Nat) → List (List Nat)
  | [] => []
  | m::ms => pinsert m (psort ms)

def evalPoly (ρ : Nat → Nat) : List (List Nat) → Nat
  | [] => 0
  | m::ms => evalMono ρ m + evalPoly ρ ms

theorem pinsert_eval (ρ) (m) (ps : List (List Nat)) :
    evalPoly ρ (pinsert m ps) = evalMono ρ m + evalPoly ρ ps := by
  induction ps with
  | nil => rfl
  | cons n ns ih =>
      unfold pinsert
      split
      · rfl
      · change evalMono ρ n + evalPoly ρ (pinsert m ns) = evalMono ρ m + (evalMono ρ n + evalPoly ρ ns)
        rw [ih]
        rw [← Nat.add_assoc (evalMono ρ n) (evalMono ρ m) (evalPoly ρ ns)]
        rw [Nat.add_comm (evalMono ρ n) (evalMono ρ m)]
        rw [Nat.add_assoc (evalMono ρ m) (evalMono ρ n) (evalPoly ρ ns)]

theorem psort_eval (ρ) (ps : List (List Nat)) :
    evalPoly ρ (psort ps) = evalPoly ρ ps := by
  induction ps with
  | nil => rfl
  | cons m ms ih =>
      change evalPoly ρ (pinsert m (psort ms)) = evalMono ρ m + evalPoly ρ ms
      rw [pinsert_eval, ih]


theorem evalPoly_append (ρ) (ps qs : List (List Nat)) :
    evalPoly ρ (ps ++ qs) = evalPoly ρ ps + evalPoly ρ qs := by
  induction ps with
  | nil => exact (Nat.zero_add (evalPoly ρ qs)).symm
  | cons m ms ih =>
      change evalMono ρ m + evalPoly ρ (ms ++ qs) = (evalMono ρ m + evalPoly ρ ms) + evalPoly ρ qs
      rw [ih, Nat.add_assoc]

def padd (ps qs : List (List Nat)) : List (List Nat) := psort (ps ++ qs)

theorem padd_eval (ρ) (ps qs) :
    evalPoly ρ (padd ps qs) = evalPoly ρ ps + evalPoly ρ qs := by
  unfold padd
  rw [psort_eval, evalPoly_append]

def monoMul (m n : List Nat) : List Nat := vsort (m ++ n)

theorem monoMul_eval (ρ) (m n) :
    evalMono ρ (monoMul m n) = evalMono ρ m * evalMono ρ n := by
  unfold monoMul
  rw [vsort_eval, evalMono_append]

def monoMapMul (m : List Nat) : List (List Nat) → List (List Nat)
  | [] => []
  | n::ns => monoMul m n :: monoMapMul m ns

def monoProducts : List (List Nat) → List (List Nat) → List (List Nat)
  | [], _ => []
  | m::ms, ns => monoMapMul m ns ++ monoProducts ms ns

theorem monoMapMul_eval (ρ) (m) (ns : List (List Nat)) :
    evalPoly ρ (monoMapMul m ns) = evalMono ρ m * evalPoly ρ ns := by
  induction ns with
  | nil => exact (Nat.mul_zero (evalMono ρ m)).symm
  | cons n ns ih =>
      change (evalMono ρ (monoMul m n) + evalPoly ρ (monoMapMul m ns)) =
        evalMono ρ m * (evalMono ρ n + evalPoly ρ ns)
      rw [monoMul_eval, ih, Nat.mul_add]

theorem monoProducts_eval (ρ) (ms ns : List (List Nat)) :
    evalPoly ρ (monoProducts ms ns) = evalPoly ρ ms * evalPoly ρ ns := by
  induction ms with
  | nil => exact (Nat.zero_mul (evalPoly ρ ns)).symm
  | cons m ms ih =>
      change evalPoly ρ (monoMapMul m ns ++ monoProducts ms ns) =
        (evalMono ρ m + evalPoly ρ ms) * evalPoly ρ ns
      rw [evalPoly_append, monoMapMul_eval, ih, nadd_mul]

def pmul (ps qs : List (List Nat)) : List (List Nat) := psort (monoProducts ps qs)

theorem pmul_eval (ρ) (ps qs) :
    evalPoly ρ (pmul ps qs) = evalPoly ρ ps * evalPoly ρ qs := by
  unfold pmul
  rw [psort_eval, monoProducts_eval]

inductive NX where
  | zero
  | unit
  | var (i : Nat)
  | add (a b : NX)
  | mul (a b : NX)

def nxEval (ρ : Nat → Nat) : NX → Nat
  | .zero => 0
  | .unit => 1
  | .var i => ρ i
  | .add a b => nxEval ρ a + nxEval ρ b
  | .mul a b => nxEval ρ a * nxEval ρ b

def nxNorm : NX → List (List Nat)
  | .zero => []
  | .unit => [[]]
  | .var i => [[i]]
  | .add a b => padd (nxNorm a) (nxNorm b)
  | .mul a b => pmul (nxNorm a) (nxNorm b)

theorem nxNorm_eval (ρ) (e : NX) : evalPoly ρ (nxNorm e) = nxEval ρ e := by
  induction e with
  | zero => rfl
  | unit => rfl
  | var i =>
      change (ρ i * 1 + 0) = ρ i
      rw [Nat.mul_one, Nat.add_zero]
  | add a b iha ihb =>
      change evalPoly ρ (padd (nxNorm a) (nxNorm b)) = nxEval ρ a + nxEval ρ b
      rw [padd_eval, iha, ihb]
  | mul a b iha ihb =>
      change evalPoly ρ (pmul (nxNorm a) (nxNorm b)) = nxEval ρ a * nxEval ρ b
      rw [pmul_eval, iha, ihb]

theorem nx_eval_eq_of_norm_eq {ρ} {a b : NX} (h : nxNorm a = nxNorm b) :
    nxEval ρ a = nxEval ρ b := by
  have ha := nxNorm_eval ρ a
  have hb := nxNorm_eval ρ b
  rw [← ha, ← hb, h]

end NPoly

open NPoly


theorem nadd_right_cancel {a b c:Nat} : a+c = b+c → a=b := by
  induction c with
  | zero =>
      intro h
      rw [Nat.add_zero, Nat.add_zero] at h
      exact h
  | succ c ih =>
      intro h
      -- a+c+1 = b+c+1, succ injective
      have hs : (a+c).succ = (b+c).succ := h
      exact ih (Nat.succ.inj hs)
theorem nadd_left_cancel {a b c:Nat} : c+a = c+b → a=b := by
  rw [Nat.add_comm c a, Nat.add_comm c b]
  exact nadd_right_cancel

theorem nexists_eq_add_of_le {a b : Nat} : a ≤ b → ∃ k, b = a+k := by
  intro h
  induction h with
  | refl => exact ⟨0, rfl⟩
  | step hle ih =>
      cases ih with
      | intro k hk =>
          exists k+1
          rw [hk]
          rfl
def zdiff : Nat → Nat → Int
  | 0, 0 => 0
  | p+1, 0 => Int.ofNat (p+1)
  | 0, m+1 => Int.negSucc m
  | p+1, m+1 => zdiff p m


theorem zdiff_cancel (p m k : Nat) : zdiff (p+k) (m+k) = zdiff p m := by
  induction k with
  | zero => rfl
  | succ k ih =>
      change zdiff ((p+k)+1) ((m+k)+1) = zdiff p m
      change zdiff (p+k) (m+k) = zdiff p m
      exact ih

theorem zdiff_pos (k:Nat) : zdiff k 0 = Int.ofNat k := by
  cases k <;> rfl
theorem zdiff_neg (k:Nat) : zdiff 0 k = Int.negOfNat k := by
  cases k <;> rfl

theorem zdiff_eq_ofNat_of_eq_add {p m k:Nat} (h : p = m+k) : zdiff p m = Int.ofNat k := by
  rw [h]
  have hc := zdiff_cancel k 0 m
  rw [Nat.add_comm k m, Nat.zero_add] at hc
  rw [zdiff_pos] at hc
  exact hc

theorem zdiff_eq_neg_of_eq_add {p m k:Nat} (h : m = p+k) : zdiff p m = Int.negOfNat k := by
  rw [h]
  have hc := zdiff_cancel 0 k p
  rw [Nat.zero_add, Nat.add_comm k p] at hc
  rw [zdiff_neg] at hc
  exact hc



theorem zdiff_self (p:Nat) : zdiff p p = 0 := by
  have h := zdiff_cancel 0 0 p
  rw [Nat.zero_add] at h
  change zdiff p p = zdiff 0 0
  exact h

theorem zdiff_mul_ofNat_pos (p m d : Nat) :
    zdiff p m * Int.ofNat d = zdiff (p*d) (m*d) := by
  cases Nat.le_total m p with
  | inl hmp =>
      cases nexists_eq_add_of_le hmp with
      | intro k hk =>
          have hz := zdiff_eq_ofNat_of_eq_add hk
          rw [hz, hk]
          change Int.ofNat (k*d) = zdiff ((m+k)*d) (m*d)
          rw [nadd_mul]
          exact (zdiff_eq_ofNat_of_eq_add (m:=m*d) (k:=k*d) rfl).symm
  | inr hpm =>
      cases nexists_eq_add_of_le hpm with
      | intro k hk =>
          cases k with
          | zero =>
              rw [Nat.add_zero] at hk
              rw [hk, zdiff_self]
              change Int.ofNat (0*d) = zdiff (p*d) (p*d)
              rw [Nat.zero_mul, zdiff_self]
              rfl
          | succ k =>
              have hz := zdiff_eq_neg_of_eq_add (k:=k+1) hk
              rw [hz, hk]
              change Int.negOfNat ((k+1)*d) = zdiff (p*d) ((p+(k+1))*d)
              have hdistr : (p+(k+1))*d = p*d+(k+1)*d := nadd_mul p (k+1) d
              rw [hdistr]
              exact (zdiff_eq_neg_of_eq_add (p:=p*d) (m:=p*d+(k+1)*d) (k:=(k+1)*d) rfl).symm
theorem int_negOfNat_inj {a b:Nat} (h : Int.negOfNat a = Int.negOfNat b) : a=b := by
  cases a with
  | zero =>
      cases b with
      | zero => rfl
      | succ b => cases h
  | succ a =>
      cases b with
      | zero => cases h
      | succ b =>
          have hs : a=b := Int.negSucc.inj h
          rw [hs]
theorem int_ofNat_eq_negOfNat_zero {a b:Nat} (h : Int.ofNat a = Int.negOfNat b) : a=0 ∧ b=0 := by
  cases b with
  | zero =>
      have ha : a=0 := Int.ofNat.inj h
      exact ⟨ha, rfl⟩
  | succ b => cases h
open NPoly
theorem nlin4 (m q k l : Nat) : (m+k)+(q+l) = (q+m)+(k+l) := by
  let ρ : Nat → Nat := fun i => match i with | 0 => m | 1 => q | 2 => k | 3 => l | _ => 0
  exact nx_eval_eq_of_norm_eq (ρ:=ρ)
    (a := NX.add (NX.add (NX.var 0) (NX.var 2)) (NX.add (NX.var 1) (NX.var 3)))
    (b := NX.add (NX.add (NX.var 1) (NX.var 0)) (NX.add (NX.var 2) (NX.var 3))) rfl

theorem nlin1 (m n k : Nat) : (m+k)+n = (n+k)+m := by
  let ρ : Nat → Nat := fun i => match i with | 0 => m | 1 => n | 2 => k | _ => 0
  exact nx_eval_eq_of_norm_eq (ρ:=ρ)
    (a := NX.add (NX.add (NX.var 0) (NX.var 2)) (NX.var 1))
    (b := NX.add (NX.add (NX.var 1) (NX.var 2)) (NX.var 0)) rfl


theorem nlin_nested (p q k : Nat) : p+(q+k) = q+(p+k) := by
  let ρ : Nat → Nat := fun i => match i with | 0 => p | 1 => q | 2 => k | _ => 0
  exact nx_eval_eq_of_norm_eq (ρ:=ρ)
    (a := NX.add (NX.var 0) (NX.add (NX.var 1) (NX.var 2)))
    (b := NX.add (NX.var 1) (NX.add (NX.var 0) (NX.var 2))) rfl

theorem zdiff_rep (p m : Nat) :
    (∃ k, p = m+k ∧ zdiff p m = Int.ofNat k) ∨
    (∃ k, m = p+k ∧ zdiff p m = Int.negOfNat k) := by
  cases Nat.le_total m p with
  | inl h =>
      cases nexists_eq_add_of_le h with
      | intro k hk =>
          exact Or.inl ⟨k, hk, zdiff_eq_ofNat_of_eq_add hk⟩
  | inr h =>
      cases nexists_eq_add_of_le h with
      | intro k hk =>
          exact Or.inr ⟨k, hk, zdiff_eq_neg_of_eq_add hk⟩

theorem balance_of_zdiff_eq {p m q n : Nat} (h : zdiff p m = zdiff q n) :
    p+n = q+m := by
  cases zdiff_rep p m with
  | inl hp =>
      cases hp with
      | intro kp hpmore =>
          cases hpmore with
          | intro hpadd hpz =>
              cases zdiff_rep q n with
              | inl hq =>
                  cases hq with
                  | intro kq hqmore =>
                      cases hqmore with
                      | intro hqadd hqz =>
                          rw [hpz, hqz] at h
                          have hk : kp = kq := Int.ofNat.inj h
                          rw [hpadd, hqadd, hk]
                          exact nlin1 m n kq
              | inr hq =>
                  cases hq with
                  | intro kq hqmore =>
                      cases hqmore with
                      | intro hqadd hqz =>
                          rw [hpz, hqz] at h
                          have hz := int_ofNat_eq_negOfNat_zero h
                          cases hz with
                          | intro hkp hkq =>
                              rw [hpadd, hqadd, hkp, hkq]
                              rw [Nat.add_zero, Nat.add_zero]
                              exact Nat.add_comm m q
  | inr hp =>
      cases hp with
      | intro kp hpmore =>
          cases hpmore with
          | intro hpadd hpz =>
              cases zdiff_rep q n with
              | inl hq =>
                  cases hq with
                  | intro kq hqmore =>
                      cases hqmore with
                      | intro hqadd hqz =>
                          rw [hpz, hqz] at h
                          have hz := int_ofNat_eq_negOfNat_zero h.symm
                          cases hz with
                          | intro hkq hkp =>
                              rw [hpadd, hqadd, hkp, hkq]
                              rw [Nat.add_zero, Nat.add_zero]
                              exact Nat.add_comm p n
              | inr hq =>
                  cases hq with
                  | intro kq hqmore =>
                      cases hqmore with
                      | intro hqadd hqz =>
                          rw [hpz, hqz] at h
                          have hk : kp = kq := int_negOfNat_inj h
                          -- hpadd : m = p+kp, hqadd : n = q+kq
                          rw [hpadd, hqadd, hk]
                          exact nlin_nested p q kq
theorem ncross1_zero {m q k l : Nat} (h : (m+k)+(q+l) = q+m) : k=0 ∧ l=0 := by
  rw [nlin4 m q k l] at h
  rw [← Nat.add_zero (q+m)] at h
  have hs : k+l = 0 := nadd_left_cancel h
  exact Nat.eq_zero_of_add_eq_zero hs

theorem ncross2_lin (p q k l : Nat) : (q+l)+(p+k) = (p+q)+(l+k) := by
  let ρ : Nat → Nat := fun i => match i with | 0 => p | 1 => q | 2 => k | 3 => l | _ => 0
  exact nx_eval_eq_of_norm_eq (ρ:=ρ)
    (a := NX.add (NX.add (NX.var 1) (NX.var 3)) (NX.add (NX.var 0) (NX.var 2)))
    (b := NX.add (NX.add (NX.var 0) (NX.var 1)) (NX.add (NX.var 3) (NX.var 2))) rfl

theorem ncross2_zero {p q k l : Nat} (h : p+q = (q+l)+(p+k)) : l=0 ∧ k=0 := by
  rw [ncross2_lin p q k l] at h
  rw [← Nat.add_zero (p+q)] at h
  have hs : l+k = 0 := nadd_left_cancel h.symm
  exact Nat.eq_zero_of_add_eq_zero hs

theorem zdiff_eq_of_balance {p m q n : Nat} (hb : p+n = q+m) :
    zdiff p m = zdiff q n := by
  cases zdiff_rep p m with
  | inl hp =>
      cases hp with
      | intro kp hpmore =>
          cases hpmore with
          | intro hpadd hpz =>
              cases zdiff_rep q n with
              | inl hq =>
                  cases hq with
                  | intro kq hqmore =>
                      cases hqmore with
                      | intro hqadd hqz =>
                          rw [hpadd, hqadd] at hb
                          rw [nlin1 m n kp] at hb
                          have h1 : n+kp = n+kq := nadd_right_cancel hb
                          have hk : kp = kq := nadd_left_cancel h1
                          rw [hpz, hqz, hk]
              | inr hq =>
                  cases hq with
                  | intro kq hqmore =>
                      cases hqmore with
                      | intro hqadd hqz =>
                          rw [hpadd, hqadd] at hb
                          have hz := ncross1_zero hb
                          cases hz with
                          | intro hkp hkq =>
                              rw [hkp] at hpz
                              rw [hkq] at hqz
                              rw [hpz, hqz]
                              rfl
  | inr hp =>
      cases hp with
      | intro kp hpmore =>
          cases hpmore with
          | intro hpadd hpz =>
              cases zdiff_rep q n with
              | inl hq =>
                  cases hq with
                  | intro kq hqmore =>
                      cases hqmore with
                      | intro hqadd hqz =>
                          -- hpadd : m=p+kp, hqadd : q=n+kq
                          rw [hpadd, hqadd] at hb
                          have hz := ncross2_zero hb
                          cases hz with
                          | intro hkq hkp =>
                              rw [hkp] at hpz
                              rw [hkq] at hqz
                              rw [hpz, hqz]
                              rfl
              | inr hq =>
                  cases hq with
                  | intro kq hqmore =>
                      cases hqmore with
                      | intro hqadd hqz =>
                          rw [hpadd, hqadd] at hb
                          rw [nlin_nested p q kq] at hb
                          have h1 : p+kq = p+kp := nadd_left_cancel hb
                          have hk0 : kq = kp := nadd_left_cancel h1
                          have hk : kp = kq := hk0.symm
                          rw [hpz, hqz, hk]
theorem zdiff_eq_iff (p m q n : Nat) : zdiff p m = zdiff q n ↔ p+n = q+m :=
  ⟨balance_of_zdiff_eq, zdiff_eq_of_balance⟩
def zpos : Int → Nat
  | Int.ofNat n => n
  | Int.negSucc _ => 0
def zneg : Int → Nat
  | Int.ofNat _ => 0
  | Int.negSucc n => n+1

theorem zdiff_parts (z : Int) : zdiff (zpos z) (zneg z) = z := by
  cases z with
  | ofNat n => cases n <;> rfl
  | negSucc n => rfl

structure RatQ where
  num : Int
  den : Nat
  den_pos : 0 < den

namespace RatQ

@[reducible] def eq (a b : RatQ) := a.num * Int.ofNat b.den = b.num * Int.ofNat a.den

theorem int_mul_ofNat_zdiff (z : Int) (d : Nat) :
    z * Int.ofNat d = zdiff (zpos z * d) (zneg z * d) := by
  exact Eq.trans (congrArg (fun x => x * Int.ofNat d) (zdiff_parts z).symm) (zdiff_mul_ofNat_pos _ _ _)

theorem eq_iff_balance (a b : RatQ) :
    RatQ.eq a b ↔
      zpos a.num * b.den + zneg b.num * a.den =
      zpos b.num * a.den + zneg a.num * b.den := by
  unfold RatQ.eq
  rw [int_mul_ofNat_zdiff a.num b.den, int_mul_ofNat_zdiff b.num a.den]
  exact zdiff_eq_iff _ _ _ _
end RatQ
theorem int_mul_one_clean (z : Int) : z * Int.ofNat 1 = z := by
  cases z with
  | ofNat n =>
      change Int.ofNat (n * 1) = Int.ofNat n
      rw [Nat.mul_one]
  | negSucc n =>
      change Int.negOfNat ((n+1) * 1) = Int.negSucc n
      rw [Nat.mul_one]
      rfl
theorem int_zero_mul_clean (z : Int) : (0:Int) * z = 0 := by
  cases z with
  | ofNat n =>
      change Int.ofNat (0 * n) = 0
      rw [Nat.zero_mul]
      rfl
  | negSucc n =>
      change Int.negOfNat (0 * (n+1)) = 0
      rw [Nat.zero_mul]
      rfl

def zsignpos : Int → Nat
  | Int.ofNat _ => 1
  | Int.negSucc _ => 0
def zsignneg : Int → Nat
  | Int.ofNat _ => 0
  | Int.negSucc _ => 1
def zmag (z:Int) := zpos z + zneg z

theorem zmag_pos_of_ne_zero {z:Int} (hz : z ≠ 0) : 0 < zmag z := by
  cases z with
  | ofNat n =>
      cases n with
      | zero =>
          exfalso
          exact hz rfl
      | succ n => exact Nat.zero_lt_succ n
  | negSucc n =>
      change 0 < 0 + (n+1)
      rw [Nat.zero_add]
      exact Nat.zero_lt_succ n

namespace RatQ

def zero : RatQ := ⟨0,1,Nat.zero_lt_succ 0⟩
def one : RatQ := ⟨1,1,Nat.zero_lt_succ 0⟩
def ofNat (n:Nat) : RatQ := ⟨Int.ofNat n,1,Nat.zero_lt_succ 0⟩

theorem eq_zero_iff_num_zero (b:RatQ) : RatQ.eq b RatQ.zero ↔ b.num = 0 := by
  unfold RatQ.eq
  change b.num * Int.ofNat 1 = (0:Int) * Int.ofNat b.den ↔ b.num = 0
  rw [int_mul_one_clean, int_zero_mul_clean]

def add (a b:RatQ) : RatQ :=
  let d1 := a.den
  let d2 := b.den
  let p := zpos a.num*d2 + zpos b.num*d1
  let m := zneg a.num*d2 + zneg b.num*d1
  ⟨zdiff p m, d1*d2, Nat.mul_pos a.den_pos b.den_pos⟩

def neg (a:RatQ) : RatQ := ⟨zdiff (zneg a.num) (zpos a.num), a.den, a.den_pos⟩

def sub (a b:RatQ) : RatQ := add a (neg b)

def mul (a b:RatQ) : RatQ :=
  let p1 := zpos a.num
  let m1 := zneg a.num
  let p2 := zpos b.num
  let m2 := zneg b.num
  let p := p1*p2 + m1*m2
  let m := p1*m2 + m1*p2
  ⟨zdiff p m, a.den*b.den, Nat.mul_pos a.den_pos b.den_pos⟩

def div (a b:RatQ) (h : Not (RatQ.eq b RatQ.zero)) : RatQ :=
  let pa := zpos a.num*b.den
  let ma := zneg a.num*b.den
  let sp := zsignpos b.num
  let sm := zsignneg b.num
  let p := pa*sp + ma*sm
  let m := pa*sm + ma*sp
  have hb : b.num ≠ 0 := by
    intro hz
    exact h ((RatQ.eq_zero_iff_num_zero b).2 hz)
  ⟨zdiff p m, a.den*zmag b.num, Nat.mul_pos a.den_pos (zmag_pos_of_ne_zero hb)⟩

@[reducible] def le (a b:RatQ) :=
  zpos a.num*b.den + zneg b.num*a.den ≤
  zpos b.num*a.den + zneg a.num*b.den

@[reducible] def lt (a b:RatQ) :=
  zpos a.num*b.den + zneg b.num*a.den <
  zpos b.num*a.den + zneg a.num*b.den

end RatQ
def finSum : (d : Nat) → (Fin d → RatQ) → RatQ
  | 0, _ => RatQ.zero
  | n+1, f => RatQ.add (finSum n (fun i => f i.castSucc)) (f (Fin.last n))

def dot (d : Nat) (u v : Fin d → RatQ) := finSum d (fun i => RatQ.mul (u i) (v i))
def normSq (d : Nat) (u : Fin d → RatQ) := dot d u u

def sum1 (d:Nat) (lam : Fin d → RatQ) : RatQ := finSum d lam
def sum2 (d:Nat) (lam : Fin d → RatQ) : RatQ := normSq d lam

def PR (d:Nat) (lam : Fin d → RatQ) : RatQ :=
  let s := sum1 d lam
  let t := sum2 d lam
  if h : RatQ.eq t RatQ.zero then RatQ.zero else RatQ.div (RatQ.mul s s) t h

def kSpikeSpec (d k:Nat) (a:RatQ) (i:Fin d) : RatQ :=
  if i.val < k then a else RatQ.one

def ratFrac (a b:Nat) (h : Not (RatQ.eq (RatQ.ofNat b) RatQ.zero) := by decide) : RatQ :=
  RatQ.div (RatQ.ofNat a) (RatQ.ofNat b) h

def r303_100 := ratFrac 303 100
def r6 := RatQ.ofNat 6
def r2 := RatQ.ofNat 2

def witnessTransverseLam : Fin 64 → RatQ := kSpikeSpec 64 3 (RatQ.ofNat 6000)

theorem witness_transverse_interp_pr :
    RatQ.lt (RatQ.ofNat 3) (PR 64 witnessTransverseLam) ∧
    RatQ.lt (PR 64 witnessTransverseLam) r303_100 := by
  constructor <;> decide
theorem witness_histoconcept_pr_lt_6 :
    RatQ.lt (PR 64 (kSpikeSpec 64 3 (RatQ.ofNat 50))) r6 ∧
    RatQ.lt (PR 12 (kSpikeSpec 12 1 (RatQ.ofNat 20))) r6 := by
  constructor <;> decide

theorem pr_kspike_counterexample_sharp :
    RatQ.lt (ratFrac 111 50) (PR 3 (kSpikeSpec 3 2 (RatQ.ofNat 5))) ∧
    RatQ.eq (PR 3 (kSpikeSpec 3 2 (RatQ.ofNat 5))) (ratFrac 121 51) := by
  constructor <;> decide
def rdivTotal (a b:RatQ) : RatQ :=
  if h : RatQ.eq b RatQ.zero then RatQ.zero else RatQ.div a b h

def vec8 (a0 a1 a2 a3 a4 a5 a6 a7 : RatQ) : Fin 8 → RatQ :=
  fun i =>
    if i.val = 0 then a0 else
    if i.val = 1 then a1 else
    if i.val = 2 then a2 else
    if i.val = 3 then a3 else
    if i.val = 4 then a4 else
    if i.val = 5 then a5 else
    if i.val = 6 then a6 else a7

def applyDiag (d:Nat) (s v : Fin d → RatQ) : Fin d → RatQ :=
  fun i => RatQ.mul (s i) (v i)

def whitenSpec (d:Nat) (w lam : Fin d → RatQ) (i:Fin d) : RatQ :=
  RatQ.mul (RatQ.mul (w i) (w i)) (lam i)

def cosWithNorm (d:Nat) (u v : Fin d → RatQ) (nu nv : RatQ) : RatQ :=
  rdivTotal (dot d u v) (RatQ.mul nu nv)

def cosSqWithNorm (d:Nat) (u v : Fin d → RatQ) (nu nv : RatQ) : RatQ :=
  let c := dot d u v
  let nn := RatQ.mul nu nu
  let vn := RatQ.mul nv nv
  rdivTotal (RatQ.mul c c) (RatQ.mul nn vn)

def signedCosSqCompare (d:Nat) (u v : Fin d → RatQ) (nu nv bound : RatQ) : Prop :=
  let c2 := cosSqWithNorm d u v nu nv
  if RatQ.le RatQ.zero (dot d u v) then RatQ.lt c2 bound else RatQ.lt bound c2

def x8 : Fin 8 → RatQ := vec8
  (RatQ.ofNat 5) (RatQ.ofNat 28) (RatQ.ofNat 4) (RatQ.ofNat 4)
  RatQ.zero RatQ.zero RatQ.zero RatQ.zero
def cpos8 : Fin 8 → RatQ := vec8
  (RatQ.ofNat 1) (RatQ.ofNat 24) (RatQ.ofNat 4) (RatQ.ofNat 4)
  (RatQ.ofNat 4) RatQ.zero RatQ.zero RatQ.zero
def cneg8 : Fin 8 → RatQ := vec8
  (RatQ.ofNat 4) RatQ.zero RatQ.zero RatQ.zero
  (RatQ.ofNat 28) (RatQ.ofNat 6) (RatQ.ofNat 2) (RatQ.ofNat 1)
def spikeScale8 : Fin 8 → RatQ := vec8
  (RatQ.ofNat 20) RatQ.one RatQ.one RatQ.one RatQ.one RatQ.one RatQ.one RatQ.one
def spikex8 := applyDiag 8 spikeScale8 x8
def spikecpos8 := applyDiag 8 spikeScale8 cpos8
def spikecneg8 := applyDiag 8 spikeScale8 cneg8

theorem spiked_vectors_are_applyDiag :
    spikex8 = applyDiag 8 spikeScale8 x8 ∧
    spikecpos8 = applyDiag 8 spikeScale8 cpos8 ∧
    spikecneg8 = applyDiag 8 spikeScale8 cneg8 := ⟨rfl,rfl,rfl⟩

theorem pythagorean_witness_norms :
    RatQ.eq (normSq 8 x8) (RatQ.ofNat 841) ∧
    RatQ.eq (normSq 8 cpos8) (RatQ.ofNat 625) ∧
    RatQ.eq (normSq 8 cneg8) (RatQ.ofNat 841) ∧
    RatQ.eq (normSq 8 spikex8) (RatQ.ofNat 10816) ∧
    RatQ.eq (normSq 8 spikecpos8) (RatQ.ofNat 1024) ∧
    RatQ.eq (normSq 8 spikecneg8) (RatQ.ofNat 7225) := by
  repeat constructor <;> decide

theorem pythagorean_witness_dots :
    RatQ.eq (dot 8 x8 cpos8) (RatQ.ofNat 709) ∧
    RatQ.eq (dot 8 x8 cneg8) (RatQ.ofNat 20) ∧
    RatQ.eq (dot 8 spikex8 spikecpos8) (RatQ.ofNat 2704) ∧
    RatQ.eq (dot 8 spikex8 spikecneg8) (RatQ.ofNat 8000) := by
  repeat constructor <;> decide
def whiteScale8 : Fin 8 → RatQ := vec8
  (ratFrac 1 20) RatQ.one RatQ.one RatQ.one RatQ.one RatQ.one RatQ.one RatQ.one
def whitex8 := applyDiag 8 whiteScale8 spikex8
def whitecpos8 := applyDiag 8 whiteScale8 spikecpos8
def whitecneg8 := applyDiag 8 whiteScale8 spikecneg8

def spikeEigen8 : Fin 8 → RatQ := vec8
  (RatQ.ofNat 400) RatQ.one RatQ.one RatQ.one RatQ.one RatQ.one RatQ.one RatQ.one

theorem spiked_witness_pr_lt_6 :
    RatQ.lt (PR 8 spikeEigen8) r2 := by decide

theorem iso_cosine_margin_positive :
    RatQ.lt (cosWithNorm 8 x8 cneg8 (RatQ.ofNat 29) (RatQ.ofNat 29))
      (cosWithNorm 8 x8 cpos8 (RatQ.ofNat 29) (RatQ.ofNat 25)) := by decide

theorem spiked_witness_margin_neg :
    RatQ.lt (cosWithNorm 8 spikex8 spikecpos8 (RatQ.ofNat 104) (RatQ.ofNat 32))
      (cosWithNorm 8 spikex8 spikecneg8 (RatQ.ofNat 104) (RatQ.ofNat 85)) := by decide

theorem negative_margin_from_spike :
    RatQ.lt (cosWithNorm 8 x8 cneg8 (RatQ.ofNat 29) (RatQ.ofNat 29))
      (cosWithNorm 8 x8 cpos8 (RatQ.ofNat 29) (RatQ.ofNat 25)) ∧
    RatQ.lt (cosWithNorm 8 spikex8 spikecpos8 (RatQ.ofNat 104) (RatQ.ofNat 32))
      (cosWithNorm 8 spikex8 spikecneg8 (RatQ.ofNat 104) (RatQ.ofNat 85)) := by
  constructor <;> decide

theorem wwhite_restores_witness_margin :
    RatQ.lt (cosWithNorm 8 whitex8 whitecneg8 (RatQ.ofNat 29) (RatQ.ofNat 29))
      (cosWithNorm 8 whitex8 whitecpos8 (RatQ.ofNat 29) (RatQ.ofNat 25)) := by decide

def whiteSpectrum8 : Fin 8 → RatQ := fun i => whitenSpec 8 whiteScale8 spikeEigen8 i

theorem wwhite_restores_pr_and_margin :
    RatQ.eq (PR 8 whiteSpectrum8) (RatQ.ofNat 8) ∧
    RatQ.lt (cosWithNorm 8 whitex8 whitecneg8 (RatQ.ofNat 29) (RatQ.ofNat 29))
      (cosWithNorm 8 whitex8 whitecpos8 (RatQ.ofNat 29) (RatQ.ofNat 25)) := by
  constructor <;> decide
def Vec2 := RatQ × RatQ

structure Mat2 where
  row1 : Vec2
  row2 : Vec2

def matVecMul2 (A:Mat2) (v:Vec2) : Vec2 :=
  (RatQ.add (RatQ.mul A.row1.1 v.1) (RatQ.mul A.row1.2 v.2),
   RatQ.add (RatQ.mul A.row2.1 v.1) (RatQ.mul A.row2.2 v.2))

def matMul2 (A B:Mat2) : Mat2 :=
  ⟨(RatQ.add (RatQ.mul A.row1.1 B.row1.1) (RatQ.mul A.row1.2 B.row2.1),
    RatQ.add (RatQ.mul A.row1.1 B.row1.2) (RatQ.mul A.row1.2 B.row2.2)),
   (RatQ.add (RatQ.mul A.row2.1 B.row1.1) (RatQ.mul A.row2.2 B.row2.1),
    RatQ.add (RatQ.mul A.row2.1 B.row1.2) (RatQ.mul A.row2.2 B.row2.2))⟩

def matTrans2 (A:Mat2) : Mat2 :=
  ⟨(A.row1.1,A.row2.1),(A.row1.2,A.row2.2)⟩

def det2 (A:Mat2) : RatQ :=
  RatQ.sub (RatQ.mul A.row1.1 A.row2.2) (RatQ.mul A.row1.2 A.row2.1)

def J2 : Mat2 := ⟨(RatQ.one,RatQ.zero),(RatQ.zero,RatQ.neg RatQ.one)⟩
def I2 : Mat2 := ⟨(RatQ.one,RatQ.zero),(RatQ.zero,RatQ.one)⟩

def mat2Eq (A B:Mat2) : Prop :=
  RatQ.eq A.row1.1 B.row1.1 ∧ RatQ.eq A.row1.2 B.row1.2 ∧
  RatQ.eq A.row2.1 B.row2.1 ∧ RatQ.eq A.row2.2 B.row2.2

def kreinForm2 (u v:Vec2) : RatQ :=
  RatQ.sub (RatQ.mul u.1 v.1) (RatQ.mul u.2 v.2)

def vec2Nonzero (v:Vec2) : Prop := Not (RatQ.eq v.1 RatQ.zero ∧ RatQ.eq v.2 RatQ.zero)

theorem krein2_isotropic_null_vector :
    vec2Nonzero (RatQ.one,RatQ.one) ∧
    RatQ.eq (kreinForm2 (RatQ.one,RatQ.one) (RatQ.one,RatQ.one)) RatQ.zero := by
  constructor
  · intro hz
    cases hz with
    | intro h1 _ =>
        exact (by decide : Not (RatQ.eq RatQ.one RatQ.zero)) h1
  · decide

def kreinFormPQ (p q:Nat) (up vp : Fin p → RatQ) (un vn : Fin q → RatQ) : RatQ :=
  RatQ.sub (dot p up vp) (dot q un vn)
theorem pythagorean_witness_exact_cosines :
    RatQ.eq (cosWithNorm 8 x8 cpos8 (RatQ.ofNat 29) (RatQ.ofNat 25)) (ratFrac 709 725) ∧
    RatQ.eq (cosWithNorm 8 x8 cneg8 (RatQ.ofNat 29) (RatQ.ofNat 29)) (ratFrac 20 841) ∧
    RatQ.eq (cosWithNorm 8 spikex8 spikecpos8 (RatQ.ofNat 104) (RatQ.ofNat 32)) (ratFrac 13 16) ∧
    RatQ.eq (cosWithNorm 8 spikex8 spikecneg8 (RatQ.ofNat 104) (RatQ.ofNat 85)) (ratFrac 200 221) := by
  repeat constructor <;> decide

theorem signed_cos_sq_compare_concrete :
    signedCosSqCompare 8 spikex8 spikecpos8 (RatQ.ofNat 104) (RatQ.ofNat 32) (ratFrac 40000 48841) := by
  unfold signedCosSqCompare
  decide
theorem concrete_wwhite_spectrum_eq_one :
    ∀ i, RatQ.eq (whitenSpec 8 whiteScale8 spikeEigen8 i) RatQ.one := by decide

theorem wwhite_recovers_witness_vectors :
    (∀ i, RatQ.eq (whitex8 i) (x8 i)) ∧
    (∀ i, RatQ.eq (whitecpos8 i) (cpos8 i)) ∧
    (∀ i, RatQ.eq (whitecneg8 i) (cneg8 i)) := by
  repeat constructor <;> decide

def RatQ.square (a:RatQ) : RatQ := RatQ.mul a a

def pairSqSum : (d:Nat) → (Fin d → RatQ) → RatQ
  | 0, _ => RatQ.zero
  | n+1, f =>
      RatQ.add (pairSqSum n (fun i => f i.castSucc))
        (finSum n (fun i => RatQ.square (RatQ.sub (f i.castSucc) (f (Fin.last n)))))

structure FinPerm (d:Nat) where
  toFun : Fin d → Fin d
  invFun : Fin d → Fin d
  left_inv : ∀ i, invFun (toFun i) = i
  right_inv : ∀ i, toFun (invFun i) = i

def permuteVec (d:Nat) (π:FinPerm d) (v:Fin d → RatQ) : Fin d → RatQ :=
  fun i => v (π.invFun i)

def dot2 (u v:Vec2) : RatQ :=
  RatQ.add (RatQ.mul u.1 v.1) (RatQ.mul u.2 v.2)

def orth2 (Q:Mat2) : Prop :=
  RatQ.eq (dot2 (Q.row1.1,Q.row2.1) (Q.row1.1,Q.row2.1)) RatQ.one ∧
  RatQ.eq (dot2 (Q.row1.2,Q.row2.2) (Q.row1.2,Q.row2.2)) RatQ.one ∧
  RatQ.eq (dot2 (Q.row1.1,Q.row2.1) (Q.row1.2,Q.row2.2)) RatQ.zero

-- appended universal RatQ algebra
theorem nmul_right_cancel_clean {a b c : Nat} (hc : 0 < c) (h : a*c = b*c) : a = b :=
  Nat.le_antisymm (Nat.le_of_mul_le_mul_right (Nat.le_of_eq h) hc)
    (Nat.le_of_mul_le_mul_right (Nat.le_of_eq h.symm) hc)

theorem zdiff_mul_eq_of_balance {p m q n dp dq : Nat}
    (h : p*dq + n*dp = q*dp + m*dq) :
    zdiff p m * Int.ofNat dq = zdiff q n * Int.ofNat dp := by
  rw [zdiff_mul_ofNat_pos p m dq]
  rw [zdiff_mul_ofNat_pos q n dp]
  exact zdiff_eq_of_balance h


theorem nat_trans_l_rearr (x1 y1 d1 x2 y2 d2 x3 y3 d3 : Nat) : ((x1*d2+y2*d1)*d3)+((x2*d3+y3*d2)*d1) = (x1*d3*d2+y3*d1*d2)+(x2*d1*d3+y2*d1*d3) := by
  let ρ : Nat → Nat := fun i => match i with | 0 => x1 | 1 => y1 | 2 => d1 | 3 => x2 | 4 => y2 | 5 => d2 | 6 => x3 | 7 => y3 | 8 => d3 | _ => 0
  exact NPoly.nx_eval_eq_of_norm_eq (ρ:=ρ) (a := (NPoly.NX.add (NPoly.NX.mul (NPoly.NX.add (NPoly.NX.mul (NPoly.NX.var 0) (NPoly.NX.var 5)) (NPoly.NX.mul (NPoly.NX.var 4) (NPoly.NX.var 2))) (NPoly.NX.var 8)) (NPoly.NX.mul (NPoly.NX.add (NPoly.NX.mul (NPoly.NX.var 3) (NPoly.NX.var 8)) (NPoly.NX.mul (NPoly.NX.var 7) (NPoly.NX.var 5))) (NPoly.NX.var 2)))) (b := (NPoly.NX.add (NPoly.NX.add (NPoly.NX.mul (NPoly.NX.mul (NPoly.NX.var 0) (NPoly.NX.var 8)) (NPoly.NX.var 5)) (NPoly.NX.mul (NPoly.NX.mul (NPoly.NX.var 7) (NPoly.NX.var 2)) (NPoly.NX.var 5))) (NPoly.NX.add (NPoly.NX.mul (NPoly.NX.mul (NPoly.NX.var 3) (NPoly.NX.var 2)) (NPoly.NX.var 8)) (NPoly.NX.mul (NPoly.NX.mul (NPoly.NX.var 4) (NPoly.NX.var 2)) (NPoly.NX.var 8))))) rfl


theorem nat_trans_r_rearr (x1 y1 d1 x2 y2 d2 x3 y3 d3 : Nat) : ((x2*d1+y1*d2)*d3)+((x3*d2+y2*d3)*d1) = (x3*d1*d2+y1*d3*d2)+(x2*d1*d3+y2*d1*d3) := by
  let ρ : Nat → Nat := fun i => match i with | 0 => x1 | 1 => y1 | 2 => d1 | 3 => x2 | 4 => y2 | 5 => d2 | 6 => x3 | 7 => y3 | 8 => d3 | _ => 0
  exact NPoly.nx_eval_eq_of_norm_eq (ρ:=ρ) (a := (NPoly.NX.add (NPoly.NX.mul (NPoly.NX.add (NPoly.NX.mul (NPoly.NX.var 3) (NPoly.NX.var 2)) (NPoly.NX.mul (NPoly.NX.var 1) (NPoly.NX.var 5))) (NPoly.NX.var 8)) (NPoly.NX.mul (NPoly.NX.add (NPoly.NX.mul (NPoly.NX.var 6) (NPoly.NX.var 5)) (NPoly.NX.mul (NPoly.NX.var 4) (NPoly.NX.var 8))) (NPoly.NX.var 2)))) (b := (NPoly.NX.add (NPoly.NX.add (NPoly.NX.mul (NPoly.NX.mul (NPoly.NX.var 6) (NPoly.NX.var 2)) (NPoly.NX.var 5)) (NPoly.NX.mul (NPoly.NX.mul (NPoly.NX.var 1) (NPoly.NX.var 8)) (NPoly.NX.var 5))) (NPoly.NX.add (NPoly.NX.mul (NPoly.NX.mul (NPoly.NX.var 3) (NPoly.NX.var 2)) (NPoly.NX.var 8)) (NPoly.NX.mul (NPoly.NX.mul (NPoly.NX.var 4) (NPoly.NX.var 2)) (NPoly.NX.var 8))))) rfl

theorem nat_balance_trans {x1 y1 d1 x2 y2 d2 x3 y3 d3 : Nat}
    (h1 : x1*d2 + y2*d1 = x2*d1 + y1*d2)
    (h2 : x2*d3 + y3*d2 = x3*d2 + y2*d3)
    (hd2 : 0 < d2) :
    x1*d3 + y3*d1 = x3*d1 + y1*d3 := by
  have hs1 : (x1*d2 + y2*d1)*d3 = (x2*d1 + y1*d2)*d3 := congrArg (fun z => z*d3) h1
  have hs2 : (x2*d3 + y3*d2)*d1 = (x3*d2 + y2*d3)*d1 := congrArg (fun z => z*d1) h2
  have hsum : (x1*d2 + y2*d1)*d3 + (x2*d3 + y3*d2)*d1 =
      (x2*d1 + y1*d2)*d3 + (x3*d2 + y2*d3)*d1 := by
    rw [hs1, hs2]
  have hl := nat_trans_l_rearr x1 y1 d1 x2 y2 d2 x3 y3 d3
  have hr := nat_trans_r_rearr x1 y1 d1 x2 y2 d2 x3 y3 d3
  rw [hl, hr] at hsum
  have hc := nadd_right_cancel hsum
  rw [← nadd_mul (x1*d3) (y3*d1) d2, ← nadd_mul (x3*d1) (y1*d3) d2] at hc
  exact nmul_right_cancel_clean hd2 hc

namespace RatQ

theorem eq_refl (a : RatQ) : RatQ.eq a a := rfl

theorem eq_symm (a b : RatQ) (h : RatQ.eq a b) : RatQ.eq b a := h.symm

theorem eq_trans (a b c : RatQ) (hab : RatQ.eq a b) (hbc : RatQ.eq b c) : RatQ.eq a c := by
  exact (RatQ.eq_iff_balance a c).2 (nat_balance_trans ((RatQ.eq_iff_balance a b).1 hab) ((RatQ.eq_iff_balance b c).1 hbc) b.den_pos)

end RatQ


theorem nat_add_comm_balance (pa ma da pb mb db : Nat) : (pa*db+pb*da)*(db*da)+(mb*da+ma*db)*(da*db) = (pb*da+pa*db)*(da*db)+(ma*db+mb*da)*(db*da) := by
  let ρ : Nat → Nat := fun i => match i with | 0 => pa | 1 => ma | 2 => da | 3 => pb | 4 => mb | 5 => db | _ => 0
  exact NPoly.nx_eval_eq_of_norm_eq (ρ:=ρ) (a := (NPoly.NX.add (NPoly.NX.mul (NPoly.NX.add (NPoly.NX.mul (NPoly.NX.var 0) (NPoly.NX.var 5)) (NPoly.NX.mul (NPoly.NX.var 3) (NPoly.NX.var 2))) (NPoly.NX.mul (NPoly.NX.var 5) (NPoly.NX.var 2))) (NPoly.NX.mul (NPoly.NX.add (NPoly.NX.mul (NPoly.NX.var 4) (NPoly.NX.var 2)) (NPoly.NX.mul (NPoly.NX.var 1) (NPoly.NX.var 5))) (NPoly.NX.mul (NPoly.NX.var 2) (NPoly.NX.var 5))))) (b := (NPoly.NX.add (NPoly.NX.mul (NPoly.NX.add (NPoly.NX.mul (NPoly.NX.var 3) (NPoly.NX.var 2)) (NPoly.NX.mul (NPoly.NX.var 0) (NPoly.NX.var 5))) (NPoly.NX.mul (NPoly.NX.var 2) (NPoly.NX.var 5))) (NPoly.NX.mul (NPoly.NX.add (NPoly.NX.mul (NPoly.NX.var 1) (NPoly.NX.var 5)) (NPoly.NX.mul (NPoly.NX.var 4) (NPoly.NX.var 2))) (NPoly.NX.mul (NPoly.NX.var 5) (NPoly.NX.var 2))))) rfl


theorem nat_mul_comm_balance (pa ma da pb mb db : Nat) : (pa*pb+ma*mb)*(db*da)+(pb*ma+mb*pa)*(da*db) = (pb*pa+mb*ma)*(da*db)+(pa*mb+ma*pb)*(db*da) := by
  let ρ : Nat → Nat := fun i => match i with | 0 => pa | 1 => ma | 2 => da | 3 => pb | 4 => mb | 5 => db | _ => 0
  exact NPoly.nx_eval_eq_of_norm_eq (ρ:=ρ) (a := (NPoly.NX.add (NPoly.NX.mul (NPoly.NX.add (NPoly.NX.mul (NPoly.NX.var 0) (NPoly.NX.var 3)) (NPoly.NX.mul (NPoly.NX.var 1) (NPoly.NX.var 4))) (NPoly.NX.mul (NPoly.NX.var 5) (NPoly.NX.var 2))) (NPoly.NX.mul (NPoly.NX.add (NPoly.NX.mul (NPoly.NX.var 3) (NPoly.NX.var 1)) (NPoly.NX.mul (NPoly.NX.var 4) (NPoly.NX.var 0))) (NPoly.NX.mul (NPoly.NX.var 2) (NPoly.NX.var 5))))) (b := (NPoly.NX.add (NPoly.NX.mul (NPoly.NX.add (NPoly.NX.mul (NPoly.NX.var 3) (NPoly.NX.var 0)) (NPoly.NX.mul (NPoly.NX.var 4) (NPoly.NX.var 1))) (NPoly.NX.mul (NPoly.NX.var 2) (NPoly.NX.var 5))) (NPoly.NX.mul (NPoly.NX.add (NPoly.NX.mul (NPoly.NX.var 0) (NPoly.NX.var 4)) (NPoly.NX.mul (NPoly.NX.var 1) (NPoly.NX.var 3))) (NPoly.NX.mul (NPoly.NX.var 5) (NPoly.NX.var 2))))) rfl

namespace RatQ

theorem add_comm (a b : RatQ) : RatQ.eq (RatQ.add a b) (RatQ.add b a) := by
  unfold RatQ.eq RatQ.add
  apply zdiff_mul_eq_of_balance
  exact nat_add_comm_balance (zpos a.num) (zneg a.num) a.den (zpos b.num) (zneg b.num) b.den

theorem mul_comm (a b : RatQ) : RatQ.eq (RatQ.mul a b) (RatQ.mul b a) := by
  unfold RatQ.eq RatQ.mul
  apply zdiff_mul_eq_of_balance
  exact nat_mul_comm_balance (zpos a.num) (zneg a.num) a.den (zpos b.num) (zneg b.num) b.den

end RatQ


-- reusable raw pair solver for RatQ ring identities
theorem zdiff_decompose : ∀ p m : Nat, ∃ k, p = zpos (zdiff p m) + k ∧ m = zneg (zdiff p m) + k
  | 0, 0 => ⟨0, rfl, rfl⟩
  | p+1, 0 => ⟨0, rfl, rfl⟩
  | 0, m+1 => ⟨0, rfl, rfl⟩
  | p+1, m+1 => by
      cases zdiff_decompose p m with
      | intro k hk =>
          cases hk with
          | intro hp hm =>
              exact ⟨k+1, congrArg Nat.succ hp, congrArg Nat.succ hm⟩

structure RRaw where
  p : Nat
  m : Nat
  d : Nat

class RRep (a : RatQ) (r : outParam RRaw) : Prop where
  num : a.num = zdiff r.p r.m
  den : a.den = r.d

def RRaw.atom (a : RatQ) : RRaw := ⟨zpos a.num,zneg a.num,a.den⟩

instance (priority := low) (a : RatQ) : RRep a (RRaw.atom a) := ⟨(zdiff_parts _).symm,rfl⟩

def RRaw.plus (a b : RRaw) : RRaw :=
  ⟨a.p*b.d+b.p*a.d,a.m*b.d+b.m*a.d,a.d*b.d⟩

def RRaw.times (a b : RRaw) : RRaw :=
  ⟨a.p*b.p+a.m*b.m,a.p*b.m+a.m*b.p,a.d*b.d⟩

def RRaw.neg (a : RRaw) : RRaw := ⟨a.m,a.p,a.d⟩

def RRaw.square (a : RRaw) : RRaw := RRaw.times a a

set_option linter.unusedSimpArgs false in
instance rrep_add (a b : RatQ) (r s : RRaw) [ha:RRep a r] [hb:RRep b s] :
    RRep (RatQ.add a b) (RRaw.plus r s) := by
  constructor
  · change zdiff (zpos a.num*b.den+zpos b.num*a.den) (zneg a.num*b.den+zneg b.num*a.den) =
      zdiff (r.p*s.d+s.p*r.d) (r.m*s.d+s.m*r.d)
    cases zdiff_decompose r.p r.m with
    | intro k hk =>
      cases hk with
      | intro hkp hkm =>
        cases zdiff_decompose s.p s.m with
        | intro l hl =>
          cases hl with
          | intro hlp hlm =>
            rw [← ha.num] at hkp hkm
            rw [← hb.num] at hlp hlm
            have hpcom : r.p*s.d+s.p*r.d =
                (zpos a.num*b.den+zpos b.num*a.den) + (k*b.den+l*a.den) := by
              rw [hkp, hlp, ← ha.den, ← hb.den]
              conv => congr <;> simp only [Nat.mul_add, nadd_mul, Nat.add_assoc, Nat.add_left_comm, Nat.add_comm, nmul_assoc, nmul_left_comm, Nat.mul_comm, Nat.mul_zero, Nat.zero_mul, Nat.one_mul, Nat.mul_one, Nat.zero_add, Nat.add_zero]
            have hmcom : r.m*s.d+s.m*r.d =
                (zneg a.num*b.den+zneg b.num*a.den) + (k*b.den+l*a.den) := by
              rw [hkm, hlm, ← ha.den, ← hb.den]
              conv => congr <;> simp only [Nat.mul_add, nadd_mul, Nat.add_assoc, Nat.add_left_comm, Nat.add_comm, nmul_assoc, nmul_left_comm, Nat.mul_comm, Nat.mul_zero, Nat.zero_mul, Nat.one_mul, Nat.mul_one, Nat.zero_add, Nat.add_zero]
            rw [hpcom, hmcom]
            exact (zdiff_cancel _ _ _).symm
  · change a.den*b.den = r.d*s.d
    rw [ha.den,hb.den]

set_option linter.unusedSimpArgs false in
instance rrep_mul (a b : RatQ) (r s : RRaw) [ha:RRep a r] [hb:RRep b s] :
    RRep (RatQ.mul a b) (RRaw.times r s) := by
  constructor
  · change zdiff (zpos a.num*zpos b.num+zneg a.num*zneg b.num) (zpos a.num*zneg b.num+zneg a.num*zpos b.num) =
      zdiff (r.p*s.p+r.m*s.m) (r.p*s.m+r.m*s.p)
    cases zdiff_decompose r.p r.m with
    | intro k hk =>
      cases hk with
      | intro hkp hkm =>
        cases zdiff_decompose s.p s.m with
        | intro l hl =>
          cases hl with
          | intro hlp hlm =>
            rw [← ha.num] at hkp hkm
            rw [← hb.num] at hlp hlm
            have hpcom : r.p*s.p+r.m*s.m =
                (zpos a.num*zpos b.num+zneg a.num*zneg b.num) +
                  (k*(zpos b.num+zneg b.num)+l*(zpos a.num+zneg a.num)+(k*l+k*l)) := by
              rw [hkp, hlp, hkm, hlm]
              conv => congr <;> simp only [Nat.mul_add, nadd_mul, Nat.add_assoc, Nat.add_left_comm, Nat.add_comm, nmul_assoc, nmul_left_comm, Nat.mul_comm, Nat.mul_zero, Nat.zero_mul, Nat.one_mul, Nat.mul_one, Nat.zero_add, Nat.add_zero]
            have hmcom : r.p*s.m+r.m*s.p =
                (zpos a.num*zneg b.num+zneg a.num*zpos b.num) +
                  (k*(zpos b.num+zneg b.num)+l*(zpos a.num+zneg a.num)+(k*l+k*l)) := by
              rw [hkp, hlp, hkm, hlm]
              conv => congr <;> simp only [Nat.mul_add, nadd_mul, Nat.add_assoc, Nat.add_left_comm, Nat.add_comm, nmul_assoc, nmul_left_comm, Nat.mul_comm, Nat.mul_zero, Nat.zero_mul, Nat.one_mul, Nat.mul_one, Nat.zero_add, Nat.add_zero]
            rw [hpcom, hmcom]
            exact (zdiff_cancel _ _ _).symm
  · change a.den*b.den = r.d*s.d
    rw [ha.den,hb.den]

instance rrep_neg (a : RatQ) (r : RRaw) [ha:RRep a r] :
    RRep (RatQ.neg a) (RRaw.neg r) := by
  constructor
  · change zdiff (zneg a.num) (zpos a.num) = zdiff r.m r.p
    cases zdiff_decompose r.p r.m with
    | intro k hk =>
      cases hk with
      | intro hkp hkm =>
        rw [← ha.num] at hkp hkm
        rw [hkm,hkp]
        exact (zdiff_cancel _ _ _).symm
  · change a.den = r.d
    exact ha.den

instance rrep_zero : RRep RatQ.zero ⟨0,0,1⟩ := ⟨rfl,rfl⟩
instance rrep_one : RRep RatQ.one ⟨1,0,1⟩ := ⟨rfl,rfl⟩
instance rrep_ofNat (n : Nat) : RRep (RatQ.ofNat n) ⟨n,0,1⟩ := ⟨(zdiff_pos n).symm,rfl⟩

instance rrep_sub (a b : RatQ) (r s : RRaw) [RRep a r] [RRep b s] :
    RRep (RatQ.sub a b) (RRaw.plus r (RRaw.neg s)) := by
  change RRep (RatQ.add a (RatQ.neg b)) (RRaw.plus r (RRaw.neg s))
  infer_instance

instance rrep_square (a : RatQ) (r : RRaw) [RRep a r] :
    RRep (RatQ.square a) (RRaw.square r) := by
  change RRep (RatQ.mul a a) (RRaw.times r r)
  infer_instance

theorem rawEq (a b : RatQ) {r s : RRaw} [ha : RRep a r] [hb : RRep b s]
    (h : r.p*s.d + s.m*r.d = s.p*r.d + r.m*s.d) : RatQ.eq a b := by
  unfold RatQ.eq
  rw [ha.num,hb.num,ha.den,hb.den]
  exact zdiff_mul_eq_of_balance h

set_option maxHeartbeats 4000000

namespace RatQ

set_option linter.unusedSimpArgs false in
theorem zero_add (a : RatQ) : RatQ.eq (RatQ.add RatQ.zero a) a := by
  apply rawEq
  conv => congr <;> simp only [RRaw.plus, RRaw.times, RRaw.neg, RRaw.square, RRaw.atom, Nat.mul_add, nadd_mul, Nat.add_assoc, Nat.add_left_comm, Nat.add_comm, nmul_assoc, nmul_left_comm, Nat.mul_comm, Nat.mul_zero, Nat.zero_mul, Nat.one_mul, Nat.mul_one, Nat.zero_add, Nat.add_zero]

set_option linter.unusedSimpArgs false in
theorem add_zero (a : RatQ) : RatQ.eq (RatQ.add a RatQ.zero) a := by
  apply rawEq
  conv => congr <;> simp only [RRaw.plus, RRaw.times, RRaw.neg, RRaw.square, RRaw.atom, Nat.mul_add, nadd_mul, Nat.add_assoc, Nat.add_left_comm, Nat.add_comm, nmul_assoc, nmul_left_comm, Nat.mul_comm, Nat.mul_zero, Nat.zero_mul, Nat.one_mul, Nat.mul_one, Nat.zero_add, Nat.add_zero]

set_option linter.unusedSimpArgs false in
theorem one_mul (a : RatQ) : RatQ.eq (RatQ.mul RatQ.one a) a := by
  apply rawEq
  conv => congr <;> simp only [RRaw.plus, RRaw.times, RRaw.neg, RRaw.square, RRaw.atom, Nat.mul_add, nadd_mul, Nat.add_assoc, Nat.add_left_comm, Nat.add_comm, nmul_assoc, nmul_left_comm, Nat.mul_comm, Nat.mul_zero, Nat.zero_mul, Nat.one_mul, Nat.mul_one, Nat.zero_add, Nat.add_zero]

set_option linter.unusedSimpArgs false in
theorem mul_one (a : RatQ) : RatQ.eq (RatQ.mul a RatQ.one) a := by
  apply rawEq
  conv => congr <;> simp only [RRaw.plus, RRaw.times, RRaw.neg, RRaw.square, RRaw.atom, Nat.mul_add, nadd_mul, Nat.add_assoc, Nat.add_left_comm, Nat.add_comm, nmul_assoc, nmul_left_comm, Nat.mul_comm, Nat.mul_zero, Nat.zero_mul, Nat.one_mul, Nat.mul_one, Nat.zero_add, Nat.add_zero]

set_option linter.unusedSimpArgs false in
theorem zero_mul (a : RatQ) : RatQ.eq (RatQ.mul RatQ.zero a) RatQ.zero := by
  apply rawEq
  conv => congr <;> simp only [RRaw.plus, RRaw.times, RRaw.neg, RRaw.square, RRaw.atom, Nat.mul_add, nadd_mul, Nat.add_assoc, Nat.add_left_comm, Nat.add_comm, nmul_assoc, nmul_left_comm, Nat.mul_comm, Nat.mul_zero, Nat.zero_mul, Nat.one_mul, Nat.mul_one, Nat.zero_add, Nat.add_zero]

set_option linter.unusedSimpArgs false in
theorem mul_zero (a : RatQ) : RatQ.eq (RatQ.mul a RatQ.zero) RatQ.zero := by
  apply rawEq
  conv => congr <;> simp only [RRaw.plus, RRaw.times, RRaw.neg, RRaw.square, RRaw.atom, Nat.mul_add, nadd_mul, Nat.add_assoc, Nat.add_left_comm, Nat.add_comm, nmul_assoc, nmul_left_comm, Nat.mul_comm, Nat.mul_zero, Nat.zero_mul, Nat.one_mul, Nat.mul_one, Nat.zero_add, Nat.add_zero]

set_option linter.unusedSimpArgs false in
theorem add_assoc (a b c : RatQ) : RatQ.eq (RatQ.add (RatQ.add a b) c) (RatQ.add a (RatQ.add b c)) := by
  apply rawEq
  conv => congr <;> simp only [RRaw.plus, RRaw.times, RRaw.neg, RRaw.square, RRaw.atom, Nat.mul_add, nadd_mul, Nat.add_assoc, Nat.add_left_comm, Nat.add_comm, nmul_assoc, nmul_left_comm, Nat.mul_comm, Nat.mul_zero, Nat.zero_mul, Nat.one_mul, Nat.mul_one, Nat.zero_add, Nat.add_zero]

set_option linter.unusedSimpArgs false in
theorem mul_assoc (a b c : RatQ) : RatQ.eq (RatQ.mul (RatQ.mul a b) c) (RatQ.mul a (RatQ.mul b c)) := by
  apply rawEq
  conv => congr <;> simp only [RRaw.plus, RRaw.times, RRaw.neg, RRaw.square, RRaw.atom, Nat.mul_add, nadd_mul, Nat.add_assoc, Nat.add_left_comm, Nat.add_comm, nmul_assoc, nmul_left_comm, Nat.mul_comm, Nat.mul_zero, Nat.zero_mul, Nat.one_mul, Nat.mul_one, Nat.zero_add, Nat.add_zero]

set_option linter.unusedSimpArgs false in
theorem mul_add (a b c : RatQ) : RatQ.eq (RatQ.mul a (RatQ.add b c)) (RatQ.add (RatQ.mul a b) (RatQ.mul a c)) := by
  apply rawEq
  conv => congr <;> simp only [RRaw.plus, RRaw.times, RRaw.neg, RRaw.square, RRaw.atom, Nat.mul_add, nadd_mul, Nat.add_assoc, Nat.add_left_comm, Nat.add_comm, nmul_assoc, nmul_left_comm, Nat.mul_comm, Nat.mul_zero, Nat.zero_mul, Nat.one_mul, Nat.mul_one, Nat.zero_add, Nat.add_zero]

set_option linter.unusedSimpArgs false in
theorem add_mul (a b c : RatQ) : RatQ.eq (RatQ.mul (RatQ.add a b) c) (RatQ.add (RatQ.mul a c) (RatQ.mul b c)) := by
  apply rawEq
  conv => congr <;> simp only [RRaw.plus, RRaw.times, RRaw.neg, RRaw.square, RRaw.atom, Nat.mul_add, nadd_mul, Nat.add_assoc, Nat.add_left_comm, Nat.add_comm, nmul_assoc, nmul_left_comm, Nat.mul_comm, Nat.mul_zero, Nat.zero_mul, Nat.one_mul, Nat.mul_one, Nat.zero_add, Nat.add_zero]

set_option linter.unusedSimpArgs false in
theorem sub_self (a : RatQ) : RatQ.eq (RatQ.sub a a) RatQ.zero := by
  apply rawEq
  conv => congr <;> simp only [RRaw.plus, RRaw.times, RRaw.neg, RRaw.square, RRaw.atom, Nat.mul_add, nadd_mul, Nat.add_assoc, Nat.add_left_comm, Nat.add_comm, nmul_assoc, nmul_left_comm, Nat.mul_comm, Nat.mul_zero, Nat.zero_mul, Nat.one_mul, Nat.mul_one, Nat.zero_add, Nat.add_zero]

set_option linter.unusedSimpArgs false in
theorem neg_neg (a : RatQ) : RatQ.eq (RatQ.neg (RatQ.neg a)) a := by
  apply rawEq
  conv => congr <;> simp only [RRaw.plus, RRaw.times, RRaw.neg, RRaw.square, RRaw.atom, Nat.mul_add, nadd_mul, Nat.add_assoc, Nat.add_left_comm, Nat.add_comm, nmul_assoc, nmul_left_comm, Nat.mul_comm, Nat.mul_zero, Nat.zero_mul, Nat.one_mul, Nat.mul_one, Nat.zero_add, Nat.add_zero]

set_option linter.unusedSimpArgs false in
theorem neg_add (a b : RatQ) : RatQ.eq (RatQ.neg (RatQ.add a b)) (RatQ.add (RatQ.neg a) (RatQ.neg b)) := by
  apply rawEq
  conv => congr <;> simp only [RRaw.plus, RRaw.times, RRaw.neg, RRaw.square, RRaw.atom, Nat.mul_add, nadd_mul, Nat.add_assoc, Nat.add_left_comm, Nat.add_comm, nmul_assoc, nmul_left_comm, Nat.mul_comm, Nat.mul_zero, Nat.zero_mul, Nat.one_mul, Nat.mul_one, Nat.zero_add, Nat.add_zero]

set_option linter.unusedSimpArgs false in
theorem neg_mul (a b : RatQ) : RatQ.eq (RatQ.mul (RatQ.neg a) b) (RatQ.neg (RatQ.mul a b)) := by
  apply rawEq
  conv => congr <;> simp only [RRaw.plus, RRaw.times, RRaw.neg, RRaw.square, RRaw.atom, Nat.mul_add, nadd_mul, Nat.add_assoc, Nat.add_left_comm, Nat.add_comm, nmul_assoc, nmul_left_comm, Nat.mul_comm, Nat.mul_zero, Nat.zero_mul, Nat.one_mul, Nat.mul_one, Nat.zero_add, Nat.add_zero]

set_option linter.unusedSimpArgs false in
theorem mul_neg (a b : RatQ) : RatQ.eq (RatQ.mul a (RatQ.neg b)) (RatQ.neg (RatQ.mul a b)) := by
  apply rawEq
  conv => congr <;> simp only [RRaw.plus, RRaw.times, RRaw.neg, RRaw.square, RRaw.atom, Nat.mul_add, nadd_mul, Nat.add_assoc, Nat.add_left_comm, Nat.add_comm, nmul_assoc, nmul_left_comm, Nat.mul_comm, Nat.mul_zero, Nat.zero_mul, Nat.one_mul, Nat.mul_one, Nat.zero_add, Nat.add_zero]

set_option linter.unusedSimpArgs false in
theorem sub_add_cancel (a b : RatQ) : RatQ.eq (RatQ.sub (RatQ.add a b) b) a := by
  apply rawEq
  conv => congr <;> simp only [RRaw.plus, RRaw.times, RRaw.neg, RRaw.square, RRaw.atom, Nat.mul_add, nadd_mul, Nat.add_assoc, Nat.add_left_comm, Nat.add_comm, nmul_assoc, nmul_left_comm, Nat.mul_comm, Nat.mul_zero, Nat.zero_mul, Nat.one_mul, Nat.mul_one, Nat.zero_add, Nat.add_zero]

set_option linter.unusedSimpArgs false in
theorem add_sub_cancel (a b : RatQ) : RatQ.eq (RatQ.add (RatQ.sub a b) b) a := by
  apply rawEq
  conv => congr <;> simp only [RRaw.plus, RRaw.times, RRaw.neg, RRaw.square, RRaw.atom, Nat.mul_add, nadd_mul, Nat.add_assoc, Nat.add_left_comm, Nat.add_comm, nmul_assoc, nmul_left_comm, Nat.mul_comm, Nat.mul_zero, Nat.zero_mul, Nat.one_mul, Nat.mul_one, Nat.zero_add, Nat.add_zero]

theorem sub_eq_add_neg (a b : RatQ) : RatQ.eq (RatQ.sub a b) (RatQ.add a (RatQ.neg b)) :=
  RatQ.eq_refl _

set_option linter.unusedSimpArgs false in
theorem add_congr_right (a a' c : RatQ) (h : RatQ.eq a a') :
    RatQ.eq (RatQ.add a c) (RatQ.add a' c) := by
  have H := (RatQ.eq_iff_balance a a').1 h
  have hs := congrArg (fun z => z*(c.den*c.den)) H
  apply rawEq
  change (zpos a.num*c.den+zpos c.num*a.den)*(a'.den*c.den)+(zneg a'.num*c.den+zneg c.num*a'.den)*(a.den*c.den) =
    (zpos a'.num*c.den+zpos c.num*a'.den)*(a.den*c.den)+(zneg a.num*c.den+zneg c.num*a.den)*(a'.den*c.den)
  have hl :
      (zpos a.num*c.den+zpos c.num*a.den)*(a'.den*c.den)+(zneg a'.num*c.den+zneg c.num*a'.den)*(a.den*c.den)
        = (zpos a.num*a'.den+zneg a'.num*a.den)*(c.den*c.den)+(zpos c.num+zneg c.num)*a.den*a'.den*c.den := by
    conv => congr <;> simp only [Nat.mul_add, nadd_mul, Nat.add_assoc, Nat.add_left_comm, Nat.add_comm, nmul_assoc, nmul_left_comm, Nat.mul_comm, Nat.mul_zero, Nat.zero_mul, Nat.one_mul, Nat.mul_one, Nat.zero_add, Nat.add_zero]
  have hr :
      (zpos a'.num*c.den+zpos c.num*a'.den)*(a.den*c.den)+(zneg a.num*c.den+zneg c.num*a.den)*(a'.den*c.den)
        = (zpos a'.num*a.den+zneg a.num*a'.den)*(c.den*c.den)+(zpos c.num+zneg c.num)*a.den*a'.den*c.den := by
    conv => congr <;> simp only [Nat.mul_add, nadd_mul, Nat.add_assoc, Nat.add_left_comm, Nat.add_comm, nmul_assoc, nmul_left_comm, Nat.mul_comm, Nat.mul_zero, Nat.zero_mul, Nat.one_mul, Nat.mul_one, Nat.zero_add, Nat.add_zero]
  rw [hl,hr,hs]

theorem add_congr_left (a b b' : RatQ) (h : RatQ.eq b b') :
    RatQ.eq (RatQ.add a b) (RatQ.add a b') := by
  have hbcomm : RatQ.eq (RatQ.add a b) (RatQ.add b a) := RatQ.add_comm a b
  have hmid : RatQ.eq (RatQ.add b a) (RatQ.add b' a) := add_congr_right b b' a h
  have hb'comm : RatQ.eq (RatQ.add b' a) (RatQ.add a b') := RatQ.add_comm b' a
  exact RatQ.eq_trans _ _ _ hbcomm (RatQ.eq_trans _ _ _ hmid hb'comm)

theorem add_congr (a a' b b' : RatQ) (ha : RatQ.eq a a') (hb : RatQ.eq b b') :
    RatQ.eq (RatQ.add a b) (RatQ.add a' b') := by
  have hleft : RatQ.eq (RatQ.add a b) (RatQ.add a' b) := add_congr_right a a' b ha
  have hright : RatQ.eq (RatQ.add a' b) (RatQ.add a' b') := add_congr_left a' b b' hb
  exact RatQ.eq_trans _ _ _ hleft hright

set_option linter.unusedSimpArgs false in
theorem mul_congr_right (a a' c : RatQ) (h : RatQ.eq a a') :
    RatQ.eq (RatQ.mul a c) (RatQ.mul a' c) := by
  have H := (RatQ.eq_iff_balance a a').1 h
  have hspos := congrArg (fun z => z*(zpos c.num*c.den)) H
  have hsneg := congrArg (fun z => z*(zneg c.num*c.den)) H.symm
  apply rawEq
  change (zpos a.num*zpos c.num+zneg a.num*zneg c.num)*(a'.den*c.den)+(zpos a'.num*zneg c.num+zneg a'.num*zpos c.num)*(a.den*c.den) =
    (zpos a'.num*zpos c.num+zneg a'.num*zneg c.num)*(a.den*c.den)+(zpos a.num*zneg c.num+zneg a.num*zpos c.num)*(a'.den*c.den)
  have hl :
      (zpos a.num*zpos c.num+zneg a.num*zneg c.num)*(a'.den*c.den)+(zpos a'.num*zneg c.num+zneg a'.num*zpos c.num)*(a.den*c.den)
        = (zpos a.num*a'.den+zneg a'.num*a.den)*(zpos c.num*c.den)+(zpos a'.num*a.den+zneg a.num*a'.den)*(zneg c.num*c.den) := by
    conv => congr <;> simp only [Nat.mul_add, nadd_mul, Nat.add_assoc, Nat.add_left_comm, Nat.add_comm, nmul_assoc, nmul_left_comm, Nat.mul_comm, Nat.mul_zero, Nat.zero_mul, Nat.one_mul, Nat.mul_one, Nat.zero_add, Nat.add_zero]
  have hr :
      (zpos a'.num*zpos c.num+zneg a'.num*zneg c.num)*(a.den*c.den)+(zpos a.num*zneg c.num+zneg a.num*zpos c.num)*(a'.den*c.den)
        = (zpos a'.num*a.den+zneg a.num*a'.den)*(zpos c.num*c.den)+(zpos a.num*a'.den+zneg a'.num*a.den)*(zneg c.num*c.den) := by
    conv => congr <;> simp only [Nat.mul_add, nadd_mul, Nat.add_assoc, Nat.add_left_comm, Nat.add_comm, nmul_assoc, nmul_left_comm, Nat.mul_comm, Nat.mul_zero, Nat.zero_mul, Nat.one_mul, Nat.mul_one, Nat.zero_add, Nat.add_zero]
  rw [hl,hr,hspos,hsneg]

theorem mul_congr_left (a b b' : RatQ) (h : RatQ.eq b b') :
    RatQ.eq (RatQ.mul a b) (RatQ.mul a b') := by
  have hbcomm : RatQ.eq (RatQ.mul a b) (RatQ.mul b a) := RatQ.mul_comm a b
  have hmid : RatQ.eq (RatQ.mul b a) (RatQ.mul b' a) := mul_congr_right b b' a h
  have hb'comm : RatQ.eq (RatQ.mul b' a) (RatQ.mul a b') := RatQ.mul_comm b' a
  exact RatQ.eq_trans _ _ _ hbcomm (RatQ.eq_trans _ _ _ hmid hb'comm)

theorem mul_congr (a a' b b' : RatQ) (ha : RatQ.eq a a') (hb : RatQ.eq b b') :
    RatQ.eq (RatQ.mul a b) (RatQ.mul a' b') := by
  have hleft : RatQ.eq (RatQ.mul a b) (RatQ.mul a' b) := mul_congr_right a a' b ha
  have hright : RatQ.eq (RatQ.mul a' b) (RatQ.mul a' b') := mul_congr_left a' b b' hb
  exact RatQ.eq_trans _ _ _ hleft hright

end RatQ


-- order foundations
theorem nle_add_right_cancel {a b c:Nat} : a+c ≤ b+c → a≤b := by
  induction c with
  | zero =>
      intro h
      rw [Nat.add_zero,Nat.add_zero] at h
      exact h
  | succ c ih =>
      intro h
      have hs : (a+c).succ ≤ (b+c).succ := h
      exact ih (Nat.le_of_succ_le_succ hs)

set_option linter.unusedSimpArgs false in
theorem rawLeIff (a b : RatQ) {r s : RRaw} [ha : RRep a r] [hb : RRep b s] :
    RatQ.le a b ↔ r.p*s.d+s.m*r.d ≤ s.p*r.d+r.m*s.d := by
  unfold RatQ.le
  cases zdiff_decompose r.p r.m with
  | intro k hk =>
    cases hk with
    | intro hkp hkm =>
      cases zdiff_decompose s.p s.m with
      | intro l hl =>
        cases hl with
        | intro hlp hlm =>
          rw [← ha.num] at hkp hkm
          rw [← hb.num] at hlp hlm
          have hleft : r.p*s.d+s.m*r.d =
              (zpos a.num*b.den+zneg b.num*a.den) + (k*b.den+l*a.den) := by
            rw [hkp, hlm, ← ha.den, ← hb.den]
            conv => congr <;> simp only [Nat.mul_add, nadd_mul, Nat.add_assoc, Nat.add_left_comm, Nat.add_comm, nmul_assoc, nmul_left_comm, Nat.mul_comm, Nat.mul_zero, Nat.zero_mul, Nat.one_mul, Nat.mul_one, Nat.zero_add, Nat.add_zero]
          have hright : s.p*r.d+r.m*s.d =
              (zpos b.num*a.den+zneg a.num*b.den) + (k*b.den+l*a.den) := by
            rw [hlp, hkm, ← ha.den, ← hb.den]
            conv => congr <;> simp only [Nat.mul_add, nadd_mul, Nat.add_assoc, Nat.add_left_comm, Nat.add_comm, nmul_assoc, nmul_left_comm, Nat.mul_comm, Nat.mul_zero, Nat.zero_mul, Nat.one_mul, Nat.mul_one, Nat.zero_add, Nat.add_zero]
          constructor
          · intro hcanon
            have hplus := Nat.add_le_add_right hcanon (k*b.den+l*a.den)
            rw [← hleft,← hright] at hplus
            exact hplus
          · intro hraw
            rw [hleft,hright] at hraw
            exact nle_add_right_cancel hraw

namespace RatQ

theorem le_refl (a : RatQ) : RatQ.le a a := Nat.le_refl _

theorem le_antisymm (a b : RatQ) (hab : RatQ.le a b) (hba : RatQ.le b a) : RatQ.eq a b := by
  exact (RatQ.eq_iff_balance a b).2 (Nat.le_antisymm hab hba)

theorem eq_iff_le_le (a b : RatQ) : RatQ.eq a b ↔ RatQ.le a b ∧ RatQ.le b a := by
  constructor
  · intro h
    have hb := (RatQ.eq_iff_balance a b).1 h
    exact ⟨Nat.le_of_eq hb, Nat.le_of_eq hb.symm⟩
  · intro h
    exact RatQ.le_antisymm a b h.1 h.2

theorem lt_iff_not_ge (a b : RatQ) : RatQ.lt a b ↔ ¬ RatQ.le b a :=
  Nat.not_le.symm

end RatQ

theorem nat_balance_le_trans {x1 y1 d1 x2 y2 d2 x3 y3 d3 : Nat}
    (h1 : x1*d2 + y2*d1 ≤ x2*d1 + y1*d2)
    (h2 : x2*d3 + y3*d2 ≤ x3*d2 + y2*d3)
    (hd2 : 0 < d2) :
    x1*d3 + y3*d1 ≤ x3*d1 + y1*d3 := by
  have hs1 : (x1*d2 + y2*d1)*d3 ≤ (x2*d1 + y1*d2)*d3 := Nat.mul_le_mul_right d3 h1
  have hs2 : (x2*d3 + y3*d2)*d1 ≤ (x3*d2 + y2*d3)*d1 := Nat.mul_le_mul_right d1 h2
  have hsum : (x1*d2 + y2*d1)*d3 + (x2*d3 + y3*d2)*d1 ≤
      (x2*d1 + y1*d2)*d3 + (x3*d2 + y2*d3)*d1 := Nat.add_le_add hs1 hs2
  have hl := nat_trans_l_rearr x1 y1 d1 x2 y2 d2 x3 y3 d3
  have hr := nat_trans_r_rearr x1 y1 d1 x2 y2 d2 x3 y3 d3
  rw [hl, hr] at hsum
  have hc := nle_add_right_cancel hsum
  rw [← nadd_mul (x1*d3) (y3*d1) d2, ← nadd_mul (x3*d1) (y1*d3) d2] at hc
  exact Nat.le_of_mul_le_mul_right hc hd2

namespace RatQ

theorem le_trans (a b c : RatQ) (hab : RatQ.le a b) (hbc : RatQ.le b c) : RatQ.le a c :=
  nat_balance_le_trans hab hbc b.den_pos

theorem le_of_eq (a b : RatQ) (h : RatQ.eq a b) : RatQ.le a b :=
  ((RatQ.eq_iff_le_le a b).1 h).1

theorem le_congr (a a' b b' : RatQ) (ha : RatQ.eq a a') (hb : RatQ.eq b b') :
    RatQ.le a b ↔ RatQ.le a' b' := by
  constructor
  · intro h
    have h1 : RatQ.le a' a := RatQ.le_of_eq a' a (RatQ.eq_symm a a' ha)
    have h2 : RatQ.le b b' := RatQ.le_of_eq b b' hb
    exact RatQ.le_trans a' b b' (RatQ.le_trans a' a b h1 h) h2
  · intro h
    have h1 : RatQ.le a a' := RatQ.le_of_eq a a' ha
    have h2 : RatQ.le b' b := RatQ.le_of_eq b' b (RatQ.eq_symm b b' hb)
    exact RatQ.le_trans a b' b (RatQ.le_trans a a' b' h1 h) h2

theorem lt_congr (a a' b b' : RatQ) (ha : RatQ.eq a a') (hb : RatQ.eq b b') :
    RatQ.lt a b ↔ RatQ.lt a' b' := by
  constructor
  · intro hlt
    apply (RatQ.lt_iff_not_ge a' b').2
    intro hge
    have hconv := (RatQ.lt_iff_not_ge a b).1 hlt
    exact hconv ((RatQ.le_congr b b' a a' hb ha).2 hge)
  · intro hlt
    apply (RatQ.lt_iff_not_ge a b).2
    intro hge
    have hconv := (RatQ.lt_iff_not_ge a' b').1 hlt
    exact hconv ((RatQ.le_congr b b' a a' hb ha).1 hge)

end RatQ

-- Section A scalar foundation: signed integer numerator layer
theorem zdiff_eq_int_sub : ∀ p m : Nat, zdiff p m = (p:Int)-(m:Int)
  | 0,0 => rfl
  | p+1,0 => rfl
  | 0,m+1 => rfl
  | p+1,m+1 => by
      change zdiff p m = (p+1:Int)-(m+1:Int)
      rw [zdiff_eq_int_sub p m]
      omega

theorem int_eq_zpos_sub_zneg (z:Int) : z = (zpos z : Int) - (zneg z : Int) := by
  cases z <;> rfl

namespace RatQ

theorem le_iff_int (a b : RatQ) :
    RatQ.le a b ↔ a.num * (b.den:Int) ≤ b.num * (a.den:Int) := by
  unfold RatQ.le
  have ha : a.num = (zpos a.num : Int) - (zneg a.num : Int) := int_eq_zpos_sub_zneg a.num
  have hb : b.num = (zpos b.num : Int) - (zneg b.num : Int) := int_eq_zpos_sub_zneg b.num
  constructor
  · intro h
    have hc : ((zpos a.num*b.den+zneg b.num*a.den:Nat):Int) ≤
        ((zpos b.num*a.den+zneg a.num*b.den:Nat):Int) := Int.ofNat_le.2 h
    simp only [Int.natCast_add, Int.natCast_mul] at hc
    rw [ha,hb]
    simp only [Int.sub_mul]
    omega
  · intro h
    rw [ha,hb] at h
    simp only [Int.sub_mul] at h
    apply Int.ofNat_le.1
    simp only [Int.natCast_add, Int.natCast_mul]
    omega

theorem lt_iff_int (a b : RatQ) :
    RatQ.lt a b ↔ a.num * (b.den:Int) < b.num * (a.den:Int) := by
  unfold RatQ.lt
  have ha : a.num = (zpos a.num : Int) - (zneg a.num : Int) := int_eq_zpos_sub_zneg a.num
  have hb : b.num = (zpos b.num : Int) - (zneg b.num : Int) := int_eq_zpos_sub_zneg b.num
  constructor
  · intro h
    have hc : ((zpos a.num*b.den+zneg b.num*a.den:Nat):Int) <
        ((zpos b.num*a.den+zneg a.num*b.den:Nat):Int) := Int.ofNat_lt.2 h
    simp only [Int.natCast_add, Int.natCast_mul] at hc
    rw [ha,hb]
    simp only [Int.sub_mul]
    omega
  · intro h
    rw [ha,hb] at h
    simp only [Int.sub_mul] at h
    apply Int.ofNat_lt.1
    simp only [Int.natCast_add, Int.natCast_mul]
    omega

theorem add_num (a b : RatQ) :
    (RatQ.add a b).num = a.num * (b.den:Int) + b.num * (a.den:Int) := by
  change zdiff (zpos a.num*b.den+zpos b.num*a.den) (zneg a.num*b.den+zneg b.num*a.den) = _
  rw [zdiff_eq_int_sub]
  have ha : a.num = (zpos a.num : Int) - (zneg a.num : Int) := int_eq_zpos_sub_zneg a.num
  have hb : b.num = (zpos b.num : Int) - (zneg b.num : Int) := int_eq_zpos_sub_zneg b.num
  conv => rhs; rw [ha,hb]
  simp only [Int.natCast_add, Int.natCast_mul, Int.sub_mul]
  omega

theorem mul_num (a b : RatQ) :
    (RatQ.mul a b).num = a.num * b.num := by
  change zdiff (zpos a.num*zpos b.num+zneg a.num*zneg b.num) (zpos a.num*zneg b.num+zneg a.num*zpos b.num) = _
  rw [zdiff_eq_int_sub]
  have ha : a.num = (zpos a.num : Int) - (zneg a.num : Int) := int_eq_zpos_sub_zneg a.num
  have hb : b.num = (zpos b.num : Int) - (zneg b.num : Int) := int_eq_zpos_sub_zneg b.num
  conv => rhs; rw [ha,hb]
  simp only [Int.natCast_add, Int.natCast_mul, Int.sub_mul, Int.mul_sub]
  omega

theorem neg_num (a : RatQ) : (RatQ.neg a).num = -a.num := by
  change zdiff (zneg a.num) (zpos a.num) = -a.num
  rw [zdiff_eq_int_sub]
  have ha : a.num = (zpos a.num : Int) - (zneg a.num : Int) := int_eq_zpos_sub_zneg a.num
  conv => rhs; rw [ha]
  omega

theorem sub_num (a b : RatQ) :
    (RatQ.sub a b).num = a.num * (b.den:Int) - b.num * (a.den:Int) := by
  unfold RatQ.sub
  rw [add_num, neg_num]
  change a.num * (b.den:Int) + -b.num * (a.den:Int) = a.num * (b.den:Int) - b.num * (a.den:Int)
  rw [Int.neg_mul]
  omega

theorem add_den (a b : RatQ) : (RatQ.add a b).den = a.den*b.den := rfl
theorem mul_den (a b : RatQ) : (RatQ.mul a b).den = a.den*b.den := rfl
theorem neg_den (a : RatQ) : (RatQ.neg a).den = a.den := rfl
theorem sub_den (a b : RatQ) : (RatQ.sub a b).den = a.den*b.den := rfl

theorem den_nonneg_int (a : RatQ) : 0 ≤ (a.den:Int) := Int.ofNat_le.2 (Nat.zero_le _)
theorem den_pos_int (a : RatQ) : 0 < (a.den:Int) := Int.ofNat_lt.2 a.den_pos

theorem zero_le_iff_num (a : RatQ) : RatQ.le RatQ.zero a ↔ 0 ≤ a.num := by
  rw [le_iff_int]
  change (0:Int) * (a.den:Int) ≤ a.num * Int.ofNat 1 ↔ 0 ≤ a.num
  rw [int_zero_mul_clean, int_mul_one_clean]

theorem zero_lt_iff_num (a : RatQ) : RatQ.lt RatQ.zero a ↔ 0 < a.num := by
  rw [lt_iff_int]
  change (0:Int) * (a.den:Int) < a.num * Int.ofNat 1 ↔ 0 < a.num
  rw [int_zero_mul_clean, int_mul_one_clean]

end RatQ

namespace RatQ

theorem sub_nonneg_iff (a b : RatQ) : RatQ.le RatQ.zero (RatQ.sub a b) ↔ RatQ.le b a := by
  rw [zero_le_iff_num, sub_num, le_iff_int]
  exact Int.sub_nonneg

theorem sub_pos_iff (a b : RatQ) : RatQ.lt RatQ.zero (RatQ.sub a b) ↔ RatQ.lt b a := by
  rw [zero_lt_iff_num, sub_num, lt_iff_int]
  exact Int.sub_pos

theorem sub_zero_iff (a b : RatQ) : RatQ.eq (RatQ.sub a b) RatQ.zero ↔ RatQ.eq a b := by
  constructor
  · intro h
    have hn : (RatQ.sub a b).num = 0 := (RatQ.eq_zero_iff_num_zero _).1 h
    rw [sub_num] at hn
    exact (Int.sub_eq_zero).1 hn
  · intro h
    apply (RatQ.eq_zero_iff_num_zero _).2
    rw [sub_num]
    exact (Int.sub_eq_zero).2 h

theorem sq_nonneg (a : RatQ) : RatQ.le RatQ.zero (RatQ.square a) := by
  rw [zero_le_iff_num]
  unfold RatQ.square
  rw [mul_num]
  have h := Int.sq_nonneg a.num
  rw [Int.pow_succ, Int.pow_one] at h
  exact h

theorem sq_eq_zero_iff (a : RatQ) : RatQ.eq (RatQ.square a) RatQ.zero ↔ RatQ.eq a RatQ.zero := by
  constructor
  · intro h
    have hn : (RatQ.square a).num = 0 := (RatQ.eq_zero_iff_num_zero _).1 h
    unfold RatQ.square at hn
    rw [mul_num] at hn
    cases (Int.mul_eq_zero.1 hn) with
    | inl hz => exact (RatQ.eq_zero_iff_num_zero a).2 hz
    | inr hz => exact (RatQ.eq_zero_iff_num_zero a).2 hz
  · intro h
    apply (RatQ.eq_zero_iff_num_zero _).2
    unfold RatQ.square
    rw [mul_num]
    have hz : a.num = 0 := (RatQ.eq_zero_iff_num_zero a).1 h
    rw [hz]
    rfl

theorem pos_ne_zero {a : RatQ} (h : RatQ.lt RatQ.zero a) : ¬ RatQ.eq a RatQ.zero := by
  intro hz
  have hp : 0 < a.num := (zero_lt_iff_num a).1 h
  have hn : a.num = 0 := (RatQ.eq_zero_iff_num_zero a).1 hz
  omega

theorem mul_nonneg {a b : RatQ} (ha : RatQ.le RatQ.zero a) (hb : RatQ.le RatQ.zero b) :
    RatQ.le RatQ.zero (RatQ.mul a b) := by
  rw [zero_le_iff_num] at ha hb ⊢
  rw [mul_num]
  exact Int.mul_nonneg ha hb

theorem add_nonneg {a b : RatQ} (ha : RatQ.le RatQ.zero a) (hb : RatQ.le RatQ.zero b) :
    RatQ.le RatQ.zero (RatQ.add a b) := by
  rw [zero_le_iff_num] at ha hb ⊢
  rw [add_num]
  exact Int.add_nonneg (Int.mul_nonneg ha (den_nonneg_int b)) (Int.mul_nonneg hb (den_nonneg_int a))

theorem add_pos_of_nonneg_of_pos {a b : RatQ} (ha : RatQ.le RatQ.zero a) (hb : RatQ.lt RatQ.zero b) :
    RatQ.lt RatQ.zero (RatQ.add a b) := by
  rw [zero_le_iff_num] at ha
  rw [zero_lt_iff_num] at hb ⊢
  rw [add_num]
  exact Int.add_pos_of_nonneg_of_pos (Int.mul_nonneg ha (den_nonneg_int b)) (Int.mul_pos hb (den_pos_int a))

theorem mul_pos_of_pos {a b : RatQ} (ha : RatQ.lt RatQ.zero a) (hb : RatQ.lt RatQ.zero b) :
    RatQ.lt RatQ.zero (RatQ.mul a b) := by
  rw [zero_lt_iff_num] at ha hb ⊢
  rw [mul_num]
  exact Int.mul_pos ha hb

theorem nonneg_add_eq_zero_iff {a b : RatQ} (ha : RatQ.le RatQ.zero a) (hb : RatQ.le RatQ.zero b) :
    RatQ.eq (RatQ.add a b) RatQ.zero ↔ RatQ.eq a RatQ.zero ∧ RatQ.eq b RatQ.zero := by
  rw [zero_le_iff_num] at ha hb
  constructor
  · intro h
    have hn : (RatQ.add a b).num = 0 := (RatQ.eq_zero_iff_num_zero _).1 h
    rw [add_num] at hn
    have hxnon : 0 ≤ a.num * (b.den:Int) := Int.mul_nonneg ha (den_nonneg_int b)
    have hynon : 0 ≤ b.num * (a.den:Int) := Int.mul_nonneg hb (den_nonneg_int a)
    have hxz : a.num * (b.den:Int) = 0 := by omega
    have hyz : b.num * (a.den:Int) = 0 := by omega
    have ha0 : a.num = 0 := by
      cases Int.mul_eq_zero.1 hxz with
      | inl hz => exact hz
      | inr hd =>
          have hp := den_pos_int b
          omega
    have hb0 : b.num = 0 := by
      cases Int.mul_eq_zero.1 hyz with
      | inl hz => exact hz
      | inr hd =>
          have hp := den_pos_int a
          omega
    exact ⟨(RatQ.eq_zero_iff_num_zero a).2 ha0,(RatQ.eq_zero_iff_num_zero b).2 hb0⟩
  · intro h
    apply (RatQ.eq_zero_iff_num_zero _).2
    rw [add_num]
    have ha0 : a.num = 0 := (RatQ.eq_zero_iff_num_zero a).1 h.1
    have hb0 : b.num = 0 := (RatQ.eq_zero_iff_num_zero b).1 h.2
    rw [ha0,hb0,int_zero_mul_clean,int_zero_mul_clean]
    rfl

theorem add_le_add {a b c d : RatQ} (h : RatQ.le a b) (k : RatQ.le c d) :
    RatQ.le (RatQ.add a c) (RatQ.add b d) := by
  apply (sub_nonneg_iff (RatQ.add b d) (RatQ.add a c)).1
  rw [zero_le_iff_num, sub_num, add_num, add_num, add_den, add_den]
  simp only [Int.natCast_mul]
  have hx0 : 0 ≤ b.num * (a.den:Int) - a.num * (b.den:Int) := by
    have hs := (sub_nonneg_iff b a).2 h
    rw [zero_le_iff_num, sub_num] at hs
    exact hs
  have hy0 : 0 ≤ d.num * (c.den:Int) - c.num * (d.den:Int) := by
    have hs := (sub_nonneg_iff d c).2 k
    rw [zero_le_iff_num, sub_num] at hs
    exact hs
  have hring :
      (b.num * (d.den:Int) + d.num * (b.den:Int)) * ((a.den:Int)*(c.den:Int)) -
        (a.num * (c.den:Int) + c.num * (a.den:Int)) * ((b.den:Int)*(d.den:Int)) =
      (b.num * (a.den:Int) - a.num * (b.den:Int)) * ((c.den:Int)*(d.den:Int)) +
      (d.num * (c.den:Int) - c.num * (d.den:Int)) * ((a.den:Int)*(b.den:Int)) := by
    simp only [Int.add_mul, Int.mul_add, Int.sub_mul, Int.mul_sub, Int.mul_assoc, Int.mul_left_comm, Int.mul_comm]
    omega
  rw [hring]
  exact Int.add_nonneg
    (Int.mul_nonneg hx0 (Int.mul_nonneg (den_nonneg_int c) (den_nonneg_int d)))
    (Int.mul_nonneg hy0 (Int.mul_nonneg (den_nonneg_int a) (den_nonneg_int b)))

theorem mul_le_mul_of_nonneg {a b c : RatQ} (h : RatQ.le a b) (hc : RatQ.le RatQ.zero c) :
    RatQ.le (RatQ.mul a c) (RatQ.mul b c) := by
  apply (sub_nonneg_iff (RatQ.mul b c) (RatQ.mul a c)).1
  rw [zero_le_iff_num, sub_num, mul_num, mul_num, mul_den, mul_den]
  simp only [Int.natCast_mul]
  have hx0 : 0 ≤ b.num * (a.den:Int) - a.num * (b.den:Int) := by
    have hs := (sub_nonneg_iff b a).2 h
    rw [zero_le_iff_num, sub_num] at hs
    exact hs
  rw [zero_le_iff_num] at hc
  have hring :
      b.num * c.num * ((a.den:Int)*(c.den:Int)) -
        a.num * c.num * ((b.den:Int)*(c.den:Int)) =
      (b.num * (a.den:Int) - a.num * (b.den:Int)) * (c.num*(c.den:Int)) := by
    simp only [Int.sub_mul, Int.mul_sub, Int.mul_assoc, Int.mul_left_comm]
  rw [hring]
  exact Int.mul_nonneg hx0 (Int.mul_nonneg hc (den_nonneg_int c))

theorem mul_le_mul_right_iff_pos {a b c : RatQ} (hcpos : RatQ.lt RatQ.zero c) :
    RatQ.le (RatQ.mul a c) (RatQ.mul b c) ↔ RatQ.le a b := by
  constructor
  · intro h
    have hs := (sub_nonneg_iff (RatQ.mul b c) (RatQ.mul a c)).2 h
    rw [zero_le_iff_num, sub_num, mul_num, mul_num, mul_den, mul_den] at hs
    simp only [Int.natCast_mul] at hs
    have hring :
        b.num * c.num * ((a.den:Int)*(c.den:Int)) -
          a.num * c.num * ((b.den:Int)*(c.den:Int)) =
        (b.num * (a.den:Int) - a.num * (b.den:Int)) * (c.num*(c.den:Int)) := by
      simp only [Int.sub_mul, Int.mul_sub, Int.mul_assoc, Int.mul_left_comm]
    rw [hring] at hs
    rw [zero_lt_iff_num] at hcpos
    have hfac : 0 < c.num*(c.den:Int) := Int.mul_pos hcpos (den_pos_int c)
    have hx : 0 ≤ b.num * (a.den:Int) - a.num * (b.den:Int) :=
      Int.nonneg_of_mul_nonneg_left hs hfac
    apply (sub_nonneg_iff b a).1
    rw [zero_le_iff_num, sub_num]
    exact hx
  · intro h
    have hcnon : RatQ.le RatQ.zero c := by
      rw [zero_le_iff_num]
      rw [zero_lt_iff_num] at hcpos
      exact Int.le_of_lt hcpos
    exact mul_le_mul_of_nonneg h hcnon

theorem mul_lt_mul_right_iff_pos {a b c : RatQ} (hcpos : RatQ.lt RatQ.zero c) :
    RatQ.lt (RatQ.mul a c) (RatQ.mul b c) ↔ RatQ.lt a b := by
  constructor
  · intro h
    have hs := (sub_pos_iff (RatQ.mul b c) (RatQ.mul a c)).2 h
    rw [zero_lt_iff_num, sub_num, mul_num, mul_num, mul_den, mul_den] at hs
    simp only [Int.natCast_mul] at hs
    have hring :
        b.num * c.num * ((a.den:Int)*(c.den:Int)) -
          a.num * c.num * ((b.den:Int)*(c.den:Int)) =
        (b.num * (a.den:Int) - a.num * (b.den:Int)) * (c.num*(c.den:Int)) := by
      simp only [Int.sub_mul, Int.mul_sub, Int.mul_assoc, Int.mul_left_comm]
    rw [hring] at hs
    rw [zero_lt_iff_num] at hcpos
    have hfac : 0 < c.num*(c.den:Int) := Int.mul_pos hcpos (den_pos_int c)
    have hx : 0 < b.num * (a.den:Int) - a.num * (b.den:Int) :=
      Int.pos_of_mul_pos_left hs hfac
    apply (sub_pos_iff b a).1
    rw [zero_lt_iff_num, sub_num]
    exact hx
  · intro h
    apply (sub_pos_iff (RatQ.mul b c) (RatQ.mul a c)).1
    rw [zero_lt_iff_num, sub_num, mul_num, mul_num, mul_den, mul_den]
    simp only [Int.natCast_mul]
    have hx0 : 0 < b.num * (a.den:Int) - a.num * (b.den:Int) := by
      have hs := (sub_pos_iff b a).2 h
      rw [zero_lt_iff_num, sub_num] at hs
      exact hs
    rw [zero_lt_iff_num] at hcpos
    have hring :
        b.num * c.num * ((a.den:Int)*(c.den:Int)) -
          a.num * c.num * ((b.den:Int)*(c.den:Int)) =
        (b.num * (a.den:Int) - a.num * (b.den:Int)) * (c.num*(c.den:Int)) := by
      simp only [Int.sub_mul, Int.mul_sub, Int.mul_assoc, Int.mul_left_comm]
    rw [hring]
    exact Int.mul_pos hx0 (Int.mul_pos hcpos (den_pos_int c))

end RatQ

theorem zsign_mul_eq_zmag (z:Int) :
    z * ((zsignpos z : Int) - (zsignneg z : Int)) = (zmag z : Int) := by
  cases z with
  | ofNat n =>
      unfold zmag zsignpos zsignneg zpos zneg
      simp only [Int.natCast_add, Int.ofNat_eq_natCast]
      omega
  | negSucc n =>
      unfold zmag zsignpos zsignneg zpos zneg
      simp only [Int.natCast_add]
      omega

theorem int_div_cancel_rearr (A B M S AD BD:Int) (hs:B*S=M) :
    A*BD*S*B*AD = A*(AD*M*BD) := by
  rw [← hs]
  ac_rfl

namespace RatQ

theorem div_num (a b:RatQ) (h : ¬ RatQ.eq b RatQ.zero) :
    (RatQ.div a b h).num = a.num * (b.den:Int) * ((zsignpos b.num : Int) - (zsignneg b.num : Int)) := by
  unfold RatQ.div
  change zdiff ((zpos a.num*b.den)*zsignpos b.num+(zneg a.num*b.den)*zsignneg b.num)
      ((zpos a.num*b.den)*zsignneg b.num+(zneg a.num*b.den)*zsignpos b.num) = _
  rw [zdiff_eq_int_sub]
  have ha : a.num = (zpos a.num : Int) - (zneg a.num : Int) := int_eq_zpos_sub_zneg a.num
  conv => rhs; rw [ha]
  cases hbnum : b.num with
  | ofNat n =>
      unfold zsignpos zsignneg
      simp only [Int.natCast_mul, Int.natCast_add, Int.sub_mul, Int.mul_sub]
      omega
  | negSucc n =>
      unfold zsignpos zsignneg
      simp only [Int.natCast_mul, Int.natCast_add, Int.sub_mul, Int.mul_sub]
      omega

theorem div_den (a b:RatQ) (h : ¬ RatQ.eq b RatQ.zero) :
    (RatQ.div a b h).den = a.den*zmag b.num := rfl

theorem div_mul_cancel (a b : RatQ) (h : ¬ RatQ.eq b RatQ.zero) :
    RatQ.eq (RatQ.mul (RatQ.div a b h) b) a := by
  unfold RatQ.eq
  rw [mul_num, mul_den, div_num, div_den]
  simp only [Int.ofNat_eq_natCast, Int.natCast_mul]
  exact int_div_cancel_rearr a.num b.num (zmag b.num : Int)
    ((zsignpos b.num:Int)-(zsignneg b.num:Int)) (a.den:Int) (b.den:Int)
    (zsign_mul_eq_zmag b.num)

theorem rdivTotal_mul_cancel (a b : RatQ) (h : ¬ RatQ.eq b RatQ.zero) :
    RatQ.eq (RatQ.mul (rdivTotal a b) b) a := by
  unfold rdivTotal
  rw [dite_eq_right h]
  exact div_mul_cancel a b h

end RatQ

namespace RatQ
theorem eq_mul_cancel_nz {a b c : RatQ} (hc : ¬ eq c zero) : eq (mul a c) (mul b c) ↔ eq a b := by
  have hn : c.num ≠ 0 := fun h => hc ((eq_zero_iff_num_zero c).2 h)
  have hd : (c.den:Int) ≠ 0 := Int.ne_of_gt (den_pos_int c)
  have hh := @Int.mul_eq_mul_right_iff (a.num*(b.den:Int)) (b.num*(a.den:Int)) (c.num*(c.den:Int)) (Int.mul_ne_zero hn hd)
  change (mul a c).num*((mul b c).den:Int) = (mul b c).num*((mul a c).den:Int) ↔ a.num*(b.den:Int)=b.num*(a.den:Int)
  simp only [mul_num,mul_den,Int.natCast_mul]
  simpa only [Int.mul_assoc,Int.mul_left_comm,Int.mul_comm] using hh

theorem rdivTotal_le_iff {a b c : RatQ} (hb : lt zero b) : le (rdivTotal a b) c ↔ le a (mul c b) := by
  have e := rdivTotal_mul_cancel a b (pos_ne_zero hb)
  exact (mul_le_mul_right_iff_pos (a := rdivTotal a b) (b := c) hb).symm.trans (le_congr _ _ _ _ e (eq_refl _))
theorem le_rdivTotal_iff {a b c : RatQ} (hb : lt zero b) : le c (rdivTotal a b) ↔ le (mul c b) a := by
  have e := rdivTotal_mul_cancel a b (pos_ne_zero hb)
  exact (mul_le_mul_right_iff_pos (a := c) (b := rdivTotal a b) hb).symm.trans (le_congr _ _ _ _ (eq_refl _) e)
theorem rdivTotal_eq_iff {a b c : RatQ} (hb : ¬ eq b zero) : eq (rdivTotal a b) c ↔ eq a (mul c b) := by
  have e := rdivTotal_mul_cancel a b hb
  constructor
  · intro h; exact eq_trans _ _ _ (eq_symm _ _ e) (mul_congr_right _ _ _ h)
  · intro h; exact (eq_mul_cancel_nz hb).1 (eq_trans _ _ _ e h)
theorem rdivTotal_congr {a b c d : RatQ} (ha : eq a c) (hb : eq b d) : eq (rdivTotal a b) (rdivTotal c d) := by
  by_cases h : eq b zero
  · have h' := eq_trans _ _ _ (eq_symm _ _ hb) h
    simp only [rdivTotal,dite_eq_left h,dite_eq_left h']
  · have h' : ¬ eq d zero := fun z => h (eq_trans _ _ _ hb z)
    apply (rdivTotal_eq_iff h).2
    exact eq_trans _ _ _ ha (eq_trans _ _ _ (eq_symm _ _ (rdivTotal_mul_cancel c d h')) (mul_congr_left _ _ _ (eq_symm _ _ hb)))
end RatQ


namespace W8
-- The quotient is used only to rewrite cross-product equality under operations.
def rel : Setoid RatQ := ⟨RatQ.eq, RatQ.eq_refl, RatQ.eq_symm _ _, RatQ.eq_trans _ _ _⟩
abbrev Q := Quotient rel
def val (a : RatQ) : Q := Quotient.mk rel a
theorem veq {a b : RatQ} : val a = val b ↔ RatQ.eq a b := ⟨Quotient.exact (s := rel), Quotient.sound (s := rel)⟩
instance : Add Q := ⟨fun x y => Quotient.liftOn₂ x y (fun a b => val (RatQ.add a b))
  (fun _ _ _ _ h k => veq.2 (RatQ.add_congr _ _ _ _ h k))⟩
instance : Mul Q := ⟨fun x y => Quotient.liftOn₂ x y (fun a b => val (RatQ.mul a b))
  (fun _ _ _ _ h k => veq.2 (RatQ.mul_congr _ _ _ _ h k))⟩
instance : OfNat Q 0 := ⟨val RatQ.zero⟩
instance : OfNat Q 1 := ⟨val RatQ.one⟩
theorem vadd (a b) : val (RatQ.add a b) = val a + val b := rfl
theorem vmul (a b) : val (RatQ.mul a b) = val a * val b := rfl
theorem vsq (a) : val (RatQ.square a) = val a * val a := rfl
theorem vz : val RatQ.zero = 0 := rfl
theorem vo : val RatQ.one = 1 := rfl
theorem neg_factor (a : RatQ) : RatQ.eq (RatQ.neg a) (RatQ.mul (RatQ.neg RatQ.one) a) := by
  apply rawEq
  simp only [RRaw.neg, RRaw.atom, RRaw.times, Nat.one_mul, Nat.zero_mul, Nat.add_zero, Nat.add_comm]
instance : Neg Q := ⟨fun a => val (RatQ.neg RatQ.one) * a⟩
instance : Sub Q := ⟨fun x y => x + -y⟩
theorem vneg (a) : val (RatQ.neg a) = -val a := veq.2 (neg_factor a)
theorem vsub (a b) : val (RatQ.sub a b) = val a - val b := congrArg (val a + ·) (vneg b)
theorem ac (a b : Q) : a+b=b+a := Quotient.inductionOn₂ a b (fun x y => veq.2 (RatQ.add_comm x y))
theorem aa (a b c : Q) : (a+b)+c=a+(b+c) := Quotient.inductionOn₃ a b c (fun x y z => veq.2 (RatQ.add_assoc x y z))
theorem mc (a b : Q) : a*b=b*a := Quotient.inductionOn₂ a b (fun x y => veq.2 (RatQ.mul_comm x y))
theorem ma (a b c : Q) : (a*b)*c=a*(b*c) := Quotient.inductionOn₃ a b c (fun x y z => veq.2 (RatQ.mul_assoc x y z))
theorem da (a b c : Q) : a*(b+c)=a*b+a*c := Quotient.inductionOn₃ a b c (fun x y z => veq.2 (RatQ.mul_add x y z))
theorem ad (a b c : Q) : (a+b)*c=a*c+b*c := Quotient.inductionOn₃ a b c (fun x y z => veq.2 (RatQ.add_mul x y z))
theorem az (a : Q) : a+0=a := Quotient.inductionOn a (fun x => veq.2 (RatQ.add_zero x))
theorem za (a : Q) : 0+a=a := (ac ..).trans (az a)
theorem mz (a : Q) : a*0=0 := Quotient.inductionOn a (fun x => veq.2 (RatQ.mul_zero x))
theorem zm (a : Q) : 0*a=0 := (mc ..).trans (mz a)
theorem mo (a : Q) : a*1=a := Quotient.inductionOn a (fun x => veq.2 (RatQ.mul_one x))
theorem om (a : Q) : 1*a=a := (mc ..).trans (mo a)
theorem an (a : Q) : a + -a=0 := Quotient.inductionOn a (fun x => by
  change val x + -val x = 0
  rw [← vneg]; exact veq.2 (RatQ.sub_self x))
instance : Std.Associative (α := Q) (· + ·) := ⟨aa⟩
instance : Std.Commutative (α := Q) (· + ·) := ⟨ac⟩
instance : Std.Associative (α := Q) (· * ·) := ⟨ma⟩
instance : Std.Commutative (α := Q) (· * ·) := ⟨mc⟩
theorem alc (x y z : Q) : x+(y+z)=y+(x+z) := by ac_rfl
theorem mlc (x y z : Q) : x*(y*z)=y*(x*z) := by ac_rfl
theorem cancel {a b c : Q} (h : a+c=b+c) : a=b := by
  have t := congrArg (· + -c) h
  simpa only [aa,an,az] using t
-- Split a signed expression into two unsigned polynomials before normalizing.
class Parts (a : Q) (p m : outParam Q) : Prop where
  balance : a+m=p
instance (priority := low) (a : Q) : Parts a a 0 := ⟨az a⟩
instance {a b p m q n} [h : Parts a p m] [k : Parts b q n] : Parts (a+b) (p+q) (m+n) := ⟨by
  rw [← h.balance, ← k.balance]; ac_rfl⟩
instance {a b p m q n} [h : Parts a p m] [k : Parts b q n] : Parts (a*b) (p*q+m*n) (p*n+m*q) := ⟨by
  rw [← h.balance, ← k.balance]; simp only [da,ad]; ac_rfl⟩
instance {a p m} [h : Parts a p m] : Parts (-a) m p := ⟨by
  rw [← h.balance, ← aa, ac (-a) a, an, za]⟩
instance {a b p m q n} [Parts a p m] [Parts b q n] : Parts (a-b) (p+n) (m+q) :=
  inferInstanceAs (Parts (a + -b) _ _)
theorem poly (a b : Q) {p m q n} [h : Parts a p m] [k : Parts b q n] (e : p+n=q+m) : a=b := by
  apply cancel (c := m+n)
  calc a+(m+n) = (a+m)+n := (aa ..).symm
       _ = (b+n)+m := by rw [h.balance,k.balance,e]
       _ = b+(m+n) := by ac_rfl

def N (n : Nat) : Q := val (RatQ.ofNat n)
theorem n0 : N 0 = 0 := rfl
theorem n1 : N 1 = 1 := rfl
theorem ns (n : Nat) : N (n+1)=N n+1 := by
  apply veq.2; apply rawEq
  simp only [RRaw.plus, Nat.mul_one, Nat.add_zero]

def S : (d : Nat) → (Fin d → Q) → Q
  | 0,_ => 0
  | n+1,f => S n (fun i => f i.castSucc) + f (Fin.last n)
theorem sv (d) (f : Fin d → RatQ) : val (finSum d f) = S d (fun i => val (f i)) := by
  induction d with
  | zero => rfl
  | succ n ih => exact congrArg (· + val (f (Fin.last n))) (ih _)
theorem sc {d} {f g : Fin d → Q} (h : ∀ i, f i=g i) : S d f=S d g := congrArg (S d) (funext h)
theorem sadd (d) (f g : Fin d → Q) : S d (fun i => f i+g i)=S d f+S d g := by
  induction d with
  | zero => exact (az 0).symm
  | succ n ih => simp only [S,ih (fun i => f i.castSucc) (fun i => g i.castSucc)]; ac_rfl
theorem sscale (d) (c : Q) (f : Fin d → Q) : S d (fun i => c*f i)=c*S d f := by
  induction d with
  | zero => exact (mz c).symm
  | succ n ih => simp only [S,ih (fun i => f i.castSucc),da]
theorem sconst (d) (c : Q) : S d (fun _ => c)=N d*c := by
  induction d with
  | zero => exact (zm c).symm
  | succ n ih => simp only [S,ih,ns,ad,om]
theorem szero (d) : S d (fun _ => 0)=0 := (sconst d 0).trans (mz _)
end W8


-- Order and finite sums.

namespace W8
instance : LE Q := ⟨fun x y => Quotient.liftOn₂ x y RatQ.le (fun _ _ _ _ h k => propext (RatQ.le_congr _ _ _ _ h k))⟩
instance : LT Q := ⟨fun x y => Quotient.liftOn₂ x y RatQ.lt (fun _ _ _ _ h k => propext (RatQ.lt_congr _ _ _ _ h k))⟩
instance : Div Q := ⟨fun x y => Quotient.liftOn₂ x y (fun a b => val (rdivTotal a b)) (fun _ _ _ _ h k => veq.2 (RatQ.rdivTotal_congr h k))⟩
theorem vdiv (a b) : val (rdivTotal a b)=val a/val b := rfl
theorem qrefl (a : Q) : a ≤ a := by induction a using Quotient.ind with | _ a => exact RatQ.le_refl a
theorem qtrans {a b c : Q} : a ≤ b → b ≤ c → a ≤ c := by
  induction a,b,c using Quotient.inductionOn₃ with | _ a b c => exact RatQ.le_trans a b c
theorem qweak {a b : Q} : a < b → a ≤ b := by
  induction a,b using Quotient.inductionOn₂ with | _ a b => exact Nat.le_of_lt
theorem qlt {a b : Q} : a < b ↔ ¬ b ≤ a := by
  induction a,b using Quotient.inductionOn₂ with | _ a b => exact RatQ.lt_iff_not_ge a b
theorem qne {a : Q} (h : 0<a) : a ≠ 0 := fun e => qlt.1 h (e ▸ qrefl _)
theorem qadd {a b c d : Q} : a≤b → c≤d → a+c≤b+d := by
  induction a,b using Quotient.inductionOn₂ with | _ a b => induction c,d using Quotient.inductionOn₂ with | _ c d => exact RatQ.add_le_add
theorem qnn {a b : Q} (h : 0≤a) (k : 0≤b) : 0≤a+b := by simpa only [az] using qadd h k
theorem qap {a b : Q} : 0≤a → 0<b → 0<a+b := by
  induction a,b using Quotient.inductionOn₂ with | _ a b => exact RatQ.add_pos_of_nonneg_of_pos
theorem qmn {a b : Q} : 0≤a → 0≤b → 0≤a*b := by
  induction a,b using Quotient.inductionOn₂ with | _ a b => exact RatQ.mul_nonneg
theorem qmp {a b : Q} : 0<a → 0<b → 0<a*b := by
  induction a,b using Quotient.inductionOn₂ with | _ a b => exact RatQ.mul_pos_of_pos
theorem qsq (a : Q) : 0≤a*a := by induction a using Quotient.ind with | _ a => exact RatQ.sq_nonneg a
theorem qsqz (a : Q) : a*a=0 ↔ a=0 := by
  induction a using Quotient.ind with | _ a => exact veq.trans ((RatQ.sq_eq_zero_iff a).trans veq.symm)
theorem qaz {a b : Q} : 0≤a → 0≤b → (a+b=0 ↔ a=0 ∧ b=0) := by
  induction a,b using Quotient.inductionOn₂ with | _ a b =>
    intro h k; exact veq.trans ((RatQ.nonneg_add_eq_zero_iff h k).trans (and_congr veq.symm veq.symm))
theorem qsnn (a b : Q) : 0≤a-b ↔ b≤a := by
  induction a,b using Quotient.inductionOn₂ with | _ a b =>
    change 0≤val a-val b ↔ val b≤val a; rw [← vsub]; exact RatQ.sub_nonneg_iff ..
theorem qsz (a b : Q) : a-b=0 ↔ a=b := by
  induction a,b using Quotient.inductionOn₂ with | _ a b =>
    change val a-val b=0 ↔ val a=val b; rw [← vsub]; exact veq.trans ((RatQ.sub_zero_iff ..).trans veq.symm)
theorem qml {a b c : Q} : 0<c → (a*c≤b*c ↔ a≤b) := by
  induction a,b,c using Quotient.inductionOn₃ with | _ a b c => exact RatQ.mul_le_mul_right_iff_pos
theorem qmt {a b c : Q} (h : 0<c) : a*c<b*c ↔ a<b := qlt.trans ((not_congr (qml h)).trans qlt.symm)
theorem qdc {a b : Q} : b≠0 → a/b*b=a := by
  induction a,b using Quotient.inductionOn₂ with | _ a b => intro h; exact veq.2 (RatQ.rdivTotal_mul_cancel a b (fun e => h (veq.2 e)))
theorem qdl {a b c : Q} : 0<b → (a/b≤c ↔ a≤c*b) := by
  induction a,b,c using Quotient.inductionOn₃ with | _ a b c => exact RatQ.rdivTotal_le_iff
theorem qld {a b c : Q} : 0<b → (c≤a/b ↔ c*b≤a) := by
  induction a,b,c using Quotient.inductionOn₃ with | _ a b c => exact RatQ.le_rdivTotal_iff
theorem qde {a b c : Q} : b≠0 → (a/b=c ↔ a=c*b) := by
  induction a,b,c using Quotient.inductionOn₃ with | _ a b c => intro h; exact veq.trans ((RatQ.rdivTotal_eq_iff (fun e => h (veq.2 e))).trans veq.symm)
theorem npos {n : Nat} (h : 0<n) : 0<N n := by change RatQ.lt RatQ.zero (RatQ.ofNat n); simpa [RatQ.lt,RatQ.zero,RatQ.ofNat,zpos,zneg] using h
theorem nnon (n : Nat) : 0≤N n := by change RatQ.le RatQ.zero (RatQ.ofNat n); simp [RatQ.le,RatQ.zero,RatQ.ofNat,zpos,zneg]
theorem s_non {d} {f : Fin d → Q} (h : ∀ i, 0≤f i) : 0≤S d f := by
  induction d with
  | zero => exact qrefl _
  | succ n ih => exact qnn (ih (fun i => h i.castSucc)) (h _)
theorem s_pos {d} {f : Fin d → Q} (hd : 0<d) (h : ∀ i, 0<f i) : 0<S d f := by
  cases d with
  | zero => exact False.elim ((Nat.lt_irrefl _) hd)
  | succ n => exact qap (s_non (fun i => qweak (h i.castSucc))) (h _)
theorem s_zeros {d} {f : Fin d → Q} (h : ∀ i, 0≤f i) : S d f=0 ↔ ∀ i, f i=0 := by
  induction d with
  | zero => exact ⟨fun _ i => i.elim0,fun _ => rfl⟩
  | succ n ih =>
    have hs := qaz (s_non (fun i : Fin n => h i.castSucc)) (h (Fin.last n))
    constructor
    · intro e; obtain ⟨a,b⟩ := hs.1 e; exact Fin.lastCases b ((ih (fun i => h i.castSucc)).1 a)
    · intro e; exact hs.2 ⟨(ih (fun i => h i.castSucc)).2 (fun i => e i.castSucc),e _⟩
end W8
open W8

theorem finSum_congr {d} {f g : Fin d → RatQ} (h : ∀ i, RatQ.eq (f i) (g i)) : RatQ.eq (finSum d f) (finSum d g) := by
  apply veq.1; simp only [sv]; exact sc (fun i => veq.2 (h i))
theorem finSum_add (d) (f g : Fin d → RatQ) : RatQ.eq (finSum d (fun i => RatQ.add (f i) (g i))) (RatQ.add (finSum d f) (finSum d g)) := by
  apply veq.1; simp only [vadd,sv,sadd]
theorem finSum_const_mul (d) (c) (f : Fin d → RatQ) : RatQ.eq (finSum d (fun i => RatQ.mul c (f i))) (RatQ.mul c (finSum d f)) := by
  apply veq.1; simp only [vmul,sv,sscale]
theorem finSum_const (d) (c : RatQ) : RatQ.eq (finSum d (fun _ => c)) (RatQ.mul (RatQ.ofNat d) c) := by
  apply veq.1; simp only [vmul,sv,sconst,N]
theorem finSum_nonneg {d} {f : Fin d → RatQ} (h : ∀ i, RatQ.le RatQ.zero (f i)) : RatQ.le RatQ.zero (finSum d f) := by
  change (0:Q)≤val (finSum d f); rw [sv]; exact s_non h
theorem finSum_pos_of_pos {d} {f : Fin d → RatQ} (hd : 0<d) (h : ∀ i, RatQ.lt RatQ.zero (f i)) : RatQ.lt RatQ.zero (finSum d f) := by
  change (0:Q)<val (finSum d f); rw [sv]; exact s_pos hd h
theorem finSum_eq_zero_iff_all_zero {d} {f : Fin d → RatQ} (h : ∀ i, RatQ.le RatQ.zero (f i)) : RatQ.eq (finSum d f) RatQ.zero ↔ ∀ i, RatQ.eq (f i) RatQ.zero := by
  simp only [← veq,sv,vz]; exact s_zeros h


-- The dimension deficit is the sum of all squared pairwise differences.

namespace W8
def T (d) (f : Fin d → Q) := S d (fun i => f i*f i)
def P : (d : Nat) → (Fin d → Q) → Q
  | 0,_ => 0
  | n+1,f => P n (fun i => f i.castSucc) + S n (fun i => (f i.castSucc-f (Fin.last n))*(f i.castSucc-f (Fin.last n)))
theorem vt (d) (f : Fin d → RatQ) : val (sum2 d f)=T d (fun i => val (f i)) := sv ..
theorem vp (d) (f : Fin d → RatQ) : val (pairSqSum d f)=P d (fun i => val (f i)) := by
  induction d with
  | zero => rfl
  | succ n ih => simp only [pairSqSum,P,vadd,ih,sv,vsq,vsub]
theorem vpr (d) (f : Fin d → RatQ) : val (PR d f)=(S d (fun i => val (f i)) * S d (fun i => val (f i))) / T d (fun i => val (f i)) := by
  change val (rdivTotal (RatQ.square (finSum d f)) (sum2 d f)) = _
  rw [vdiv,vsq,sv,vt]
theorem tpos {d} {f : Fin d → Q} (hd : 0<d) (h : ∀ i, 0<f i) : 0<T d f := s_pos hd (fun i => qmp (h i) (h i))
theorem ple {d} (f : Fin d → Q) : 0≤P d f := by
  induction d with
  | zero => exact qrefl _
  | succ n ih => exact qnn (ih _) (s_non (fun _ => qsq _))
theorem sum_bound {d} {f : Fin d → Q} (h : ∀ i, 0≤f i) : T d f≤S d f*S d f := by
  induction d with
  | zero => simpa only [T,S,mz] using qrefl (0:Q)
  | succ n ih =>
    let g (i : Fin n) := f i.castSucc
    let x := f (Fin.last n)
    have k := ih (f := g) (fun i => h i.castSucc)
    have cross : 0≤S n g*x := qmn (s_non (fun i => h i.castSucc)) (h _)
    change T n g+x*x≤(S n g+x)*(S n g+x)
    have e : (S n g+x)*(S n g+x) = (S n g*S n g+x*x)+(S n g*x+S n g*x) := by apply poly; simp only [da,az,za,mz,zm,aa,alc,ac,mc]
    rw [e]; exact qtrans (qadd k (qrefl _)) (by simpa only [az] using qadd (qrefl (S n g*S n g+x*x)) (qnn cross cross))
theorem cross_sum (d) (g : Fin d → Q) (x : Q) : S d (fun i => (g i-x)*(g i-x)) = T d g + ((-(x+x))*S d g + N d*(x*x)) := by
  unfold T; rw [← sconst, ← sscale, ← sadd, ← sadd]; apply sc; intro i; apply poly; simp only [da,az,mz,aa,alc,ac,mc]
theorem lag (d) (f : Fin d → Q) : N d*T d f - S d f*S d f = P d f := by
  induction d with
  | zero => change (0:Q)*0-0*0=0; apply poly; simp only [az,mz]
  | succ n ih =>
    let g (i : Fin n) := f i.castSucc
    let x := f (Fin.last n)
    change N (n+1)*(T n g+x*x)-(S n g+x)*(S n g+x) = P n g+S n (fun i => (g i-x)*(g i-x))
    rw [cross_sum, ← ih g, ns]; apply poly; simp only [da,ad,az,za,mz,zm,mo,om,aa,alc,ac,ma,mc]
theorem pzero (d) (f : Fin d → Q) : P d f=0 ↔ ∀ i j, f i=f j := by
  induction d with
  | zero => exact ⟨fun _ i => i.elim0,fun _ => rfl⟩
  | succ n ih =>
    let g (i : Fin n) := f i.castSucc
    let x := f (Fin.last n)
    have zs := s_zeros (d := n) (f := fun i => (g i-x)*(g i-x)) (fun _ => qsq _)
    have splitZ := qaz (ple g) (s_non (f := fun i => (g i-x)*(g i-x)) (fun _ => qsq _))
    constructor
    · intro e
      have t := zs.1 (splitZ.1 e).2
      have same : ∀ i, f i=x := Fin.lastCases rfl (fun i => (qsz _ _).1 ((qsqz _).1 (t i)))
      exact fun i j => (same i).trans (same j).symm
    · intro h; apply splitZ.2; constructor
      · exact (ih g).2 (fun i j => h i.castSucc j.castSucc)
      · exact zs.2 (fun i => (qsqz _).2 ((qsz _ _).2 (h i.castSucc (Fin.last n))))
end W8

theorem sum1_pos {d} {lam : Fin d → RatQ} (hd : 0<d) (h : ∀ i, RatQ.lt RatQ.zero (lam i)) : RatQ.lt RatQ.zero (sum1 d lam) := finSum_pos_of_pos hd h
theorem sum2_pos {d} {lam : Fin d → RatQ} (hd : 0<d) (h : ∀ i, RatQ.lt RatQ.zero (lam i)) : RatQ.lt RatQ.zero (sum2 d lam) := finSum_pos_of_pos hd (fun i => RatQ.mul_pos_of_pos (h i) (h i))
theorem pr_ge_one {d} {lam : Fin d → RatQ} (hd : 0<d) (h : ∀ i, RatQ.lt RatQ.zero (lam i)) : RatQ.le RatQ.one (PR d lam) := by
  change (1:Q)≤val (PR d lam); rw [vpr,(qld (tpos hd (f := fun i => val (lam i)) h)),om]; exact sum_bound (f := fun i => val (lam i)) (fun i => qweak (h i))
theorem lagrange_identity (d) (lam : Fin d → RatQ) : RatQ.eq (RatQ.sub (RatQ.mul (RatQ.ofNat d) (sum2 d lam)) (RatQ.square (sum1 d lam))) (pairSqSum d lam) := by
  apply veq.1; simp only [vsub,vmul,vsq,sum1,sv,vt,vp]; exact lag ..
theorem pr_le_dim {d} {lam : Fin d → RatQ} (hd : 0<d) (h : ∀ i, RatQ.lt RatQ.zero (lam i)) : RatQ.le (PR d lam) (RatQ.ofNat d) := by
  let f (i : Fin d) := val (lam i)
  change val (PR d lam) ≤ N d; rw [vpr]; apply (qdl (tpos hd (f := f) h)).2
  apply (qsnn _ _).1; rw [lag]; exact ple f
theorem pr_eq_dim_iff_isotropic {d} {lam : Fin d → RatQ} (hd : 0<d) (h : ∀ i, RatQ.lt RatQ.zero (lam i)) : RatQ.eq (PR d lam) (RatQ.ofNat d) ↔ ∀ i j, RatQ.eq (lam i) (lam j) := by
  let f (i : Fin d) := val (lam i)
  simp only [← veq,vpr]; change S d f*S d f/T d f=N d ↔ ∀ i j, f i=f j
  rw [qde (qne (tpos hd (f := f) h)),eq_comm,← qsz,lag,pzero]
theorem pr_scale_invariant {d} {lam : Fin d → RatQ} {c : RatQ} (hd : 0<d) (hc : RatQ.lt RatQ.zero c) (h : ∀ i, RatQ.lt RatQ.zero (lam i)) : RatQ.eq (PR d (fun i => RatQ.mul c (lam i))) (PR d lam) := by
  let f (i : Fin d) := val (lam i)
  let k := val c
  have he : T d (fun i => k*f i)= (k*k)*T d f := by
    unfold T; rw [← sscale]; apply sc; intro i; change (k*f i)*(k*f i)=(k*k)*(f i*f i); ac_rfl
  apply veq.1; simp only [vpr,vmul,sscale]; change (k*S d f)*(k*S d f)/T d (fun i => k*f i)=S d f*S d f/T d f
  rw [he,qde (qne (qmp (qmp (a := k) (b := k) hc hc) (tpos hd (f := f) h)))]
  calc (k*S d f)*(k*S d f) = (k*k)*(S d f*S d f) := by ac_rfl
       _ = (k*k)*((S d f*S d f/T d f)*T d f) := congrArg ((k*k)*·) (qdc (qne (tpos hd (f := f) h))).symm
       _ = _ := by ac_rfl

-- Count the spike and its complement before clearing the positive denominators.

namespace W8
theorem count_prefix (k n : Nat) (a b : Q) : S (k+n) (fun i => if i.val<k then a else b)=N k*a+N n*b := by
  induction n with
  | zero =>
    change S k _=N k*a+N 0*b; rw [n0,zm,az,← sconst]; apply sc; intro i; exact ite_eq_left i.isLt
  | succ t ih =>
    change S (k+t) (fun i => if i.val<k then a else b)+(if k+t<k then a else b)=_
    rw [ih,ite_eq_right (by omega),ns]; apply poly; simp only [da,az,za,mz,zm,mo,alc,ac,mc]
theorem spike_val {d k : Nat} (hk : k≤d) (a : RatQ) : val (PR d (kSpikeSpec d k a)) = ((N k*val a+N (d-k))*(N k*val a+N (d-k)))/(N k*(val a*val a)+N (d-k)) := by
  obtain ⟨n,rfl⟩ := Nat.exists_eq_add_of_le hk
  have hn : k+n-k=n := by omega
  rw [hn,vpr]; unfold T
  have e (i : Fin (k+n)) : val (kSpikeSpec (k+n) k a i) = if i.val<k then val a else 1 := by unfold kSpikeSpec; split <;> rfl
  have s (i : Fin (k+n)) : val (kSpikeSpec (k+n) k a i)*val (kSpikeSpec (k+n) k a i) = if i.val<k then val a*val a else 1 := by rw [e]; split <;> simp only [mo]
  rw [sc e,sc s,count_prefix,count_prefix,mo]
theorem twice (n : Nat) : N (2*n)=N n+N n := by
  apply veq.2; apply rawEq; simp only [RRaw.plus,Nat.mul_one,Nat.add_zero,Nat.two_mul]
end W8

theorem pr_k_spike_exact {d k : Nat} (_hk : 1≤k) (hkd : k≤d) {alpha : RatQ} (_ha : RatQ.lt RatQ.zero alpha) :
    RatQ.eq (PR d (kSpikeSpec d k alpha)) (rdivTotal (RatQ.square (RatQ.add (RatQ.mul (RatQ.ofNat k) alpha) (RatQ.ofNat (d-k)))) (RatQ.add (RatQ.mul (RatQ.ofNat k) (RatQ.square alpha)) (RatQ.ofNat (d-k)))) := by
  apply veq.1; simp only [vdiv,vadd,vsq,vmul]; exact spike_val hkd alpha

theorem pr_k_spike_upper_bound {d k : Nat} (hk : 1≤k) (hkd : k≤d) {alpha : RatQ} (ha : RatQ.lt RatQ.zero alpha) :
    RatQ.le (PR d (kSpikeSpec d k alpha)) (RatQ.add (RatQ.ofNat k) (RatQ.add (rdivTotal (RatQ.ofNat (2*(d-k))) alpha) (rdivTotal (RatQ.square (RatQ.ofNat (d-k))) (RatQ.mul (RatQ.ofNat k) (RatQ.square alpha))))) := by
  let a := val alpha
  let t := N (d-k)
  let K := N k
  let D := K*(a*a)
  let u := N (2*(d-k))/a
  let v := (t*t)/D
  have hA : (0:Q)<a := ha
  have hD : 0<D := qmp (npos hk) (qmp hA hA)
  have hu : u*a=t+t := (qdc (qne hA)).trans (twice _)
  have hv : v*D=t*t := qdc (qne hD)
  have up : 0≤u := (qld hA).2 (by rw [zm]; exact nnon _)
  have vp' : 0≤v := (qld hD).2 (by rw [zm]; exact qsq t)
  have rp := qnn (nnon k) (qnn up vp')
  have rD : (K+(u+v))*D=(K*a+t)*(K*a+t) := by
    calc (K+(u+v))*D = (K*a)*(K*a)+((u*a)*(K*a)+v*D) := by dsimp only [D]; apply poly; simp only [da,az,za,mz,zm,ac,ma,mlc,mc]
         _ = _ := by rw [hu,hv]; apply poly; simp only [da,ad,az,za,mz,zm,aa,alc,ac,mlc,mc]
  change val (PR d (kSpikeSpec d k alpha))≤K+(u+v)
  rw [spike_val hkd]; apply (qdl (b := D+t) (by rw [ac D t]; exact qap (nnon _) hD)).2
  change (K*a+t)*(K*a+t)≤(K+(u+v))*(D+t)
  rw [da (K+(u+v)) D t,rD]; simpa only [az] using qadd (qrefl ((K*a+t)*(K*a+t))) (qmn rp (nnon (d-k)))

-- Positive cosine comparison, whitening, and coordinate changes.

namespace W8
theorem square_lt {a b : Q} (ha : 0<a) (hb : 0<b) : a*a<b*b ↔ a<b := by
  have e : a*a-b*b=(a-b)*(a+b) := by apply poly; simp only [da,az,mz,aa,ac,mc]
  have h := qml (a := 0) (b := a-b) (qap (qweak ha) hb)
  rw [zm] at h
  exact qlt.trans ((not_congr ((qsnn (a*a) (b*b)).symm.trans (e ▸ h.trans (qsnn a b)))).trans qlt.symm)
theorem cos_cross (u v x a b : Q) (hu : 0<u) (hv : 0<v) (hx : 0<x) (ha : 0<a) (hb : 0<b) :
    u/(x*a)<v/(x*b) ↔ (u*u)*(b*b)<(v*v)*(a*a) := by
  have h1 : u/(x*a)*(x*a)*b=u*b := congrArg (· * b) (qdc (qne (qmp hx ha)))
  have h2 : v/(x*b)*(x*b)*a=v*a := congrArg (· * a) (qdc (qne (qmp hx hb)))
  have h3 : (x*a)*b=(x*b)*a := by ac_rfl
  have h := qmt (a := u/(x*a)) (b := v/(x*b)) (qmp (qmp hx ha) hb)
  rw [← ma,h1,h3,← ma,h2] at h
  have h4 : (u*u)*(b*b)=(u*b)*(u*b) := by ac_rfl
  have h5 : (v*v)*(a*a)=(v*a)*(v*a) := by ac_rfl
  rw [h4,h5,square_lt (qmp hu hb) (qmp hv ha)]; exact h.symm
theorem single (d) (j : Fin d) (a : Q) : S d (fun i => if i=j then a else 0)=a := by
  induction d with
  | zero => exact j.elim0
  | succ n ih =>
    induction j using Fin.lastCases with
    | last =>
      have e (i : Fin n) : (if i.castSucc=Fin.last n then a else 0)=0 := ite_eq_right (Fin.ne_of_lt (Fin.castSucc_lt_last i))
      change S n _ + (if Fin.last n=Fin.last n then a else 0)=a; rw [sc e,szero,ite_eq_left rfl,za]
    | cast j =>
      have e (i : Fin n) : (if i.castSucc=j.castSucc then a else 0)=(if i=j then a else 0) := by simp only [Fin.castSucc_inj]
      change S n _ + (if Fin.last n=j.castSucc then a else 0)=a
      rw [sc e,ih,ite_eq_right (Ne.symm (Fin.ne_of_lt (Fin.castSucc_lt_last j))),az]
theorem swap (n m) (f : Fin n → Fin m → Q) : S n (fun i => S m (f i))=S m (fun j => S n (fun i => f i j)) := by
  induction n with
  | zero => exact (szero m).symm
  | succ n ih =>
    change S n (fun i => S m (f i.castSucc))+S m (f (Fin.last n)) = S m (fun j => S n (fun i => f i.castSucc j)+f (Fin.last n) j)
    rw [sadd,ih (fun i => f i.castSucc)]
theorem perm (d) (p : FinPerm d) (f : Fin d → Q) : S d (fun i => f (p.invFun i))=S d f := by
  let F (i j : Fin d) := if j=p.invFun i then f (p.invFun i) else (0:Q)
  calc S d (fun i => f (p.invFun i)) = S d (fun i => S d (F i)) := sc (fun i => (single d (p.invFun i) _).symm)
       _ = S d (fun j => S d (fun i => F i j)) := swap d d F
       _ = S d f := by
         apply sc; intro j; rw [← single d (p.toFun j) (f j)]; apply sc; intro i; unfold F
         by_cases h : i=p.toFun j
         · subst i; rw [p.left_inv]; simp only []
         · have hn : j≠p.invFun i := fun e => h ((p.right_inv i).symm.trans (congrArg p.toFun e.symm))
           rw [ite_eq_right hn,ite_eq_right h]
end W8

theorem cos_lt_of_cross_mul {d} (x c1 c2 : Fin d → RatQ) (nx nc1 nc2 : RatQ)
    (hx : RatQ.lt RatQ.zero nx) (h1 : RatQ.lt RatQ.zero nc1) (h2 : RatQ.lt RatQ.zero nc2)
    (_hnx : RatQ.eq (RatQ.square nx) (normSq d x)) (hn1 : RatQ.eq (RatQ.square nc1) (normSq d c1)) (hn2 : RatQ.eq (RatQ.square nc2) (normSq d c2))
    (hp : RatQ.lt RatQ.zero (dot d x c1)) (hq : RatQ.lt RatQ.zero (dot d x c2)) :
    RatQ.lt (cosWithNorm d x c1 nx nc1) (cosWithNorm d x c2 nx nc2) ↔ RatQ.lt (RatQ.mul (RatQ.square (dot d x c1)) (normSq d c2)) (RatQ.mul (RatQ.square (dot d x c2)) (normSq d c1)) := by
  change val (dot d x c1)/(val nx*val nc1)<val (dot d x c2)/(val nx*val nc2) ↔ _
  change _ ↔ (val (dot d x c1)*val (dot d x c1))*val (normSq d c2)<(val (dot d x c2)*val (dot d x c2))*val (normSq d c1)
  rw [← veq.2 hn1,← veq.2 hn2,vsq,vsq]; exact cos_cross _ _ _ _ _ hp hq hx h1 h2

theorem wwhite_spectrum_eq_one {d} (s : Fin d → RatQ) (h : ∀ i, RatQ.lt RatQ.zero (s i)) (i : Fin d) : RatQ.eq (whitenSpec d (fun j => rdivTotal RatQ.one (s j)) (fun j => RatQ.square (s j)) i) RatQ.one := by
  apply veq.1; let x := val (s i); change ((1/x)*(1/x))*(x*x)=1
  calc _ = (1/x*x)*(1/x*x) := by ac_rfl
       _ = 1 := by rw [qdc (a := 1) (qne (a := x) (h i)),mo]
theorem wwhite_pr_eq_dim {d} (s : Fin d → RatQ) (hd : 0<d) (h : ∀ i, RatQ.lt RatQ.zero (s i)) : RatQ.eq (PR d (whitenSpec d (fun i => rdivTotal RatQ.one (s i)) (fun i => RatQ.square (s i)))) (RatQ.ofNat d) := by
  let f := whitenSpec d (fun i => rdivTotal RatQ.one (s i)) (fun i => RatQ.square (s i))
  have eq1 (i) : RatQ.eq (f i) RatQ.one := wwhite_spectrum_eq_one s h i
  apply (pr_eq_dim_iff_isotropic hd (lam := f) (fun i => (RatQ.lt_congr _ _ _ _ (RatQ.eq_refl _) (eq1 i)).2 (by decide))).2
  exact fun i j => RatQ.eq_trans _ _ _ (eq1 i) (RatQ.eq_symm _ _ (eq1 j))
theorem perm_preserves_finSum (d) (p : FinPerm d) (f : Fin d → RatQ) : RatQ.eq (finSum d (permuteVec d p f)) (finSum d f) := by
  apply veq.1; simp only [sv,permuteVec]; exact perm d p (fun i => val (f i))
theorem perm_preserves_pr (d) (p : FinPerm d) (f : Fin d → RatQ) : RatQ.eq (PR d (permuteVec d p f)) (PR d f) := by
  apply veq.1; simp only [vpr,T,permuteVec]; rw [perm d p (fun i => val (f i)),perm d p (fun i => val (f i)*val (f i))]

theorem orth2_preserves_dot_and_normSq (Qm : Mat2) (h : orth2 Qm) (u v : Vec2) : RatQ.eq (dot2 (matVecMul2 Qm u) (matVecMul2 Qm v)) (dot2 u v) := by
  obtain ⟨h1,h2,h3⟩ := h
  have e1 := veq.2 h1; have e2 := veq.2 h2; have e3 := veq.2 h3
  simp only [dot2,vadd,vmul,vo,vz] at e1 e2 e3
  apply veq.1; simp only [dot2,matVecMul2,vadd,vmul]
  let a := val Qm.row1.1; let b := val Qm.row1.2; let c := val Qm.row2.1; let d := val Qm.row2.2
  let x := val u.1; let y := val u.2; let z := val v.1; let t := val v.2
  calc _ = (a*a+c*c)*(x*z)+(b*b+d*d)*(y*t)+(a*b+c*d)*(x*t+y*z) := by dsimp only [a,b,c,d,x,y,z,t]; apply poly; simp only [da,ad,az,za,mz,zm,aa,alc,ac,ma,mlc,mc]
       _ = _ := by change (a*a+c*c)*(x*z)+(b*b+d*d)*(y*t)+(a*b+c*d)*(x*t+y*z)=_; rw [show a*a+c*c=1 from e1,show b*b+d*d=1 from e2,show a*b+c*d=0 from e3,om,om,zm,az]

-- An indefinite form has both nonzero null vectors and negative directions.

def firstBasis (n : Nat) (i : Fin n) : RatQ := if i.val=0 then RatQ.one else RatQ.zero
theorem firstBasis_norm {n} (hn : 0<n) : RatQ.eq (normSq n (firstBasis n)) RatQ.one := by
  apply veq.1; change val (sum2 n (firstBasis n))=1
  rw [vt]; unfold T; let j : Fin n := ⟨0,hn⟩
  calc _ = S n (fun i => if i=j then 1 else 0) := by
         apply sc; intro i; by_cases eq : i=j
         · subst i; change (1:Q)*1=1; exact mo _
         · have h : i.val≠0 := fun e => eq (Fin.ext e)
           simp only [firstBasis,ite_eq_right h,ite_eq_right eq,vz,mz]
       _ = 1 := single ..
theorem kreinPQ_isotropic_null_vector (p q : Nat) (hp : 0<p) (hq : 0<q) :
    (∃ i, ¬ RatQ.eq (firstBasis p i) RatQ.zero) ∧ (∃ j, ¬ RatQ.eq (firstBasis q j) RatQ.zero) ∧
      RatQ.eq (kreinFormPQ p q (firstBasis p) (firstBasis p) (firstBasis q) (firstBasis q)) RatQ.zero := by
  refine ⟨⟨⟨0,hp⟩,?_⟩,⟨⟨0,hq⟩,?_⟩,?_⟩
  · exact (by decide : ¬ RatQ.eq RatQ.one RatQ.zero)
  · exact (by decide : ¬ RatQ.eq RatQ.one RatQ.zero)
  · apply veq.1; change val (RatQ.sub (normSq p (firstBasis p)) (normSq q (firstBasis q)))=0
    rw [vsub,veq.2 (firstBasis_norm hp),veq.2 (firstBasis_norm hq)]; exact (qsz _ _).2 rfl

theorem det2_mul (A B : Mat2) : RatQ.eq (det2 (matMul2 A B)) (RatQ.mul (det2 A) (det2 B)) := by
  apply veq.1; simp only [det2,matMul2,vsub,vmul,vadd]; apply poly; simp only [da,ad,az,za,mz,zm,aa,alc,ac,ma,mlc,mc]
theorem det2_trans (A : Mat2) : RatQ.eq (det2 (matTrans2 A)) (det2 A) := by
  apply veq.1; simp only [det2,matTrans2,vsub,vmul]; rw [mc (val A.row2.1) (val A.row1.2)]
theorem det2_congr {A B : Mat2} (h : mat2Eq A B) : RatQ.eq (det2 A) (det2 B) := by
  obtain ⟨a,b,c,d⟩ := h; apply veq.1; simp only [det2,vsub,vmul,veq.2 a,veq.2 b,veq.2 c,veq.2 d]
theorem krein2_det_obstruction (W : Mat2) :
    RatQ.eq (det2 (matMul2 (matTrans2 W) (matMul2 J2 W))) (RatQ.neg (RatQ.square (det2 W))) ∧ ¬ mat2Eq (matMul2 (matTrans2 W) (matMul2 J2 W)) I2 := by
  have e : val (det2 (matMul2 (matTrans2 W) (matMul2 J2 W))) = -(val (det2 W)*val (det2 W)) := by
    rw [veq.2 (det2_mul ..),vmul,veq.2 (det2_trans W),veq.2 (det2_mul J2 W),vmul]
    rw [veq.2 (by decide : RatQ.eq (det2 J2) (RatQ.neg RatQ.one)),vneg,vo]; apply poly; simp only [az,za,mz,zm,mo,om,ac,mc]
  constructor
  · apply veq.1; rw [vneg,vsq]; exact e
  · intro h
    have hi := (veq.2 (det2_congr h)).trans (veq.2 (by decide : RatQ.eq (det2 I2) RatQ.one))
    have negone : val (det2 W)*val (det2 W) = -(1:Q) := by
      have en : -(val (det2 W)*val (det2 W))=1 := e.symm.trans hi
      calc _ = -(-(val (det2 W)*val (det2 W))) := by apply poly; simp only [az,za,mz,zm,ac,mc]
           _ = _ := congrArg Neg.neg en
    have non := qsq (val (det2 W)); rw [negone,← vo,← vneg] at non
    exact (by decide : ¬ RatQ.le RatQ.zero (RatQ.neg RatQ.one)) non

theorem krein2_no_spd_whitening : ¬ (∃ W : Mat2, ∀ x : Vec2, RatQ.eq (dot2 (matVecMul2 W x) (matVecMul2 W x)) (kreinForm2 x x)) := by
  rintro ⟨W,h⟩; let x : Vec2 := (RatQ.zero,RatQ.one); let y := matVecMul2 W x
  have en : val (dot2 y y)=val (RatQ.neg RatQ.one) := (veq.2 (h x)).trans (veq.2 (by decide : RatQ.eq (kreinForm2 (RatQ.zero,RatQ.one) (RatQ.zero,RatQ.one)) (RatQ.neg RatQ.one)))
  have nn : (0:Q)≤val (dot2 y y) := qnn (qsq (val y.1)) (qsq (val y.2)); rw [en] at nn
  exact (by decide : ¬ RatQ.le RatQ.zero (RatQ.neg RatQ.one)) nn
theorem kreinPQ_no_spd_whitening (p q : Nat) (hq : 0<q) : ¬ (∃ W : (Fin p → RatQ) → (Fin q → RatQ) → (Fin (p+q) → RatQ), ∀ up un, RatQ.eq (normSq (p+q) (W up un)) (kreinFormPQ p q up up un un)) := by
  rintro ⟨W,h⟩; let up (_ : Fin p) := RatQ.zero; let un := firstBasis q
  have e := veq.2 (h up un)
  have nn : (0:Q)≤val (normSq (p+q) (W up un)) := by change 0≤val (sum2 _ _); rw [vt]; exact s_non (fun i => qsq _)
  have pz : val (dot p up up)=0 := by change val (sum2 _ _)=0; rw [vt]; simp only [T,up,vz,mz,szero]
  have q1 : val (dot q un un)=1 := veq.2 (firstBasis_norm hq)
  rw [e] at nn; unfold kreinFormPQ at nn; rw [vsub,pz,q1] at nn
  have conv : (0:Q)-1=val (RatQ.neg RatQ.one) := by rw [vneg,vo]; exact za _
  rw [conv] at nn; exact (by decide : ¬ RatQ.le RatQ.zero (RatQ.neg RatQ.one)) nn

def adj2 (W : Mat2) : Mat2 := ⟨(W.row2.2,RatQ.neg W.row1.2),(RatQ.neg W.row2.1,W.row1.1)⟩
theorem krein2_congruence_preserves_null (W : Mat2) (h : ¬ RatQ.eq (det2 W) RatQ.zero) :
    let v := matVecMul2 (adj2 W) (RatQ.one,RatQ.one)
    vec2Nonzero v ∧ RatQ.eq (kreinForm2 (matVecMul2 W v) (matVecMul2 W v)) RatQ.zero := by
  let v := matVecMul2 (adj2 W) (RatQ.one,RatQ.one)
  let y := matVecMul2 W v
  have e1 : val y.1=val (det2 W) := by simp only [y,v,matVecMul2,adj2,det2,vsub,vneg,vmul,vadd,vo,mo]; apply poly; simp only [az,za,mz,zm,aa,alc,ac,mc]
  have e2 : val y.2=val (det2 W) := by simp only [y,v,matVecMul2,adj2,det2,vsub,vneg,vmul,vadd,vo,mo]; apply poly; simp only [az,za,mz,zm,alc,ac,mc]
  constructor
  · intro ⟨h1,h2⟩; apply h; apply veq.1; rw [← e1]; change val W.row1.1*val v.1+val W.row1.2*val v.2=0
    rw [show val v.1=0 from veq.2 h1,show val v.2=0 from veq.2 h2,mz,mz,az]
  · apply veq.1; change val (RatQ.sub (RatQ.square y.1) (RatQ.square y.2))=0
    rw [vsub,vsq,vsq]
    rw [e1,e2]; exact (qsz _ _).2 rfl
