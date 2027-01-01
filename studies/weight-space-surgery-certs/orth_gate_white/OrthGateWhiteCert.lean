import Init
namespace OrthGateWhiteCert

abbrev Mat (r c : Nat) := Fin r -> Fin c -> Int

def sumFin {n:Nat} (f:Fin n→Int):Int := Fin.foldr n (fun i acc => f i + acc) 0

theorem sumFin_succ {n} (f:Fin (n+1)→Int) : sumFin f = f 0 + sumFin (fun i => f i.succ) := by
  unfold sumFin
  rw [Fin.foldr_succ]

theorem sumFin_congr {n} (f g:Fin n→Int) (h:∀i,f i=g i) : sumFin f=sumFin g := by
  induction n with
  | zero => rfl
  | succ n ih =>
      rw [sumFin_succ, sumFin_succ (f:=g), h 0, ih _ _ (fun i => h i.succ)]

theorem sumFin_zero {n} : sumFin (fun _ : Fin n => 0)=0 := by
  induction n with
  | zero => rfl
  | succ n ih => rw [sumFin_succ, ih]; rfl

theorem sumFin_add {n} (f g:Fin n→Int) : sumFin (fun i=>f i+g i)=sumFin f+sumFin g := by
  induction n with
  | zero => rfl
  | succ n ih =>
      rw [sumFin_succ, sumFin_succ (f:=f), sumFin_succ (f:=g)]
      rw [ih (fun i => f i.succ) (fun i => g i.succ)]
      omega

theorem sumFin_swap {r c} (f:Fin r→Fin c→Int) :
    sumFin (fun i => sumFin (fun j => f i j)) =
    sumFin (fun j => sumFin (fun i => f i j)) := by
  induction r with
  | zero =>
      rw [show sumFin (fun i : Fin 0 => sumFin (fun j => f i j)) = 0 from rfl]
      rw [← sumFin_zero (n:=c)]
      apply sumFin_congr
      intro j
      rfl
  | succ r ih =>
      rw [sumFin_succ]
      rw [ih (fun i j => f i.succ j)]
      rw [← sumFin_add]
      apply sumFin_congr
      intro j
      exact (sumFin_succ (fun i => f i j)).symm

theorem sumFin_sub {n} (f g:Fin n→Int) : sumFin (fun i=>f i-g i)=sumFin f-sumFin g := by
  induction n with
  | zero => rfl
  | succ n ih =>
      rw [sumFin_succ, sumFin_succ (f:=f), sumFin_succ (f:=g)]
      rw [ih (fun i => f i.succ) (fun i => g i.succ)]
      omega

theorem sumFin_const_mul {n} (c:Int) (f:Fin n→Int) : sumFin (fun i=>c*f i)=c*sumFin f := by
  induction n with
  | zero => simp [sumFin]
  | succ n ih =>
      rw [sumFin_succ, sumFin_succ (f:=f), ih]
      rw [← Int.mul_add]

theorem sumFin_mul_const {n} (f:Fin n→Int) (c:Int) : sumFin (fun i=>f i*c)=sumFin f*c := by
  induction n with
  | zero => simp [sumFin]
  | succ n ih =>
      rw [sumFin_succ, sumFin_succ (f:=f), ih]
      rw [← Int.add_mul]

theorem int_sq_eq_mul (a:Int):a^2=a*a := by rw [Int.pow_succ, Int.pow_one]

theorem int_sq_sub (a b:Int):(a-b)^2=a^2+b^2-2*(a*b) := by
  rw [Int.pow_succ, Int.pow_one, Int.pow_succ, Int.pow_one, Int.pow_succ, Int.pow_one]
  rw [Int.sub_eq_add_neg, Int.mul_add, Int.add_mul, Int.add_mul]
  rw [Int.neg_mul, Int.mul_neg, Int.neg_mul_neg]
  rw [Int.mul_comm b a]
  omega

theorem int_sq_add (a b:Int):(a+b)^2=a^2+b^2+2*(a*b) := by
  rw [Int.pow_succ, Int.pow_one, Int.pow_succ, Int.pow_one, Int.pow_succ, Int.pow_one]
  rw [Int.mul_add, Int.add_mul, Int.add_mul]
  rw [Int.mul_comm b a]
  omega

theorem int_sq_sub_swap (a b:Int):(a-b)^2=(b-a)^2 := by
  rw [int_sq_sub, int_sq_sub, Int.mul_comm b a]
  omega

theorem int_sq_mul (s x:Int):(s*x)^2=s^2*x^2 := by
  rw [Int.pow_succ, Int.pow_one, Int.pow_succ, Int.pow_one, Int.pow_succ, Int.pow_one]
  rw [Int.mul_assoc, Int.mul_left_comm x s x, ← Int.mul_assoc, ← Int.mul_assoc]

theorem int_sq_mul_self (n c:Int):(n*c)^2=n*(n*c^2) := by
  rw [int_sq_mul, Int.pow_succ, Int.pow_one]
  rw [Int.mul_assoc]

def matMul {m n p} (a : Mat m n) (b : Mat n p) : Mat m p :=
  fun i j => sumFin (fun h => a i h * b h j)

theorem matMul_assoc {m n p q} (a:Mat m n) (b:Mat n p) (c:Mat p q) :
  matMul (matMul a b) c = matMul a (matMul b c) := by
  apply funext; intro i
  apply funext; intro j
  unfold matMul
  -- LHS factor c out of inner sums
  have hl : (fun h => (sumFin fun l => a i l * b l h) * c h j) =
      (fun h => sumFin fun l => (a i l * b l h) * c h j) := by
    apply funext; intro h
    rw [← sumFin_mul_const]
  rw [hl]
  rw [← sumFin_swap (fun l h => (a i l * b l h) * c h j)]
  -- RHS factor a out
  have hr : (fun l => a i l * (sumFin fun h => b l h * c h j)) =
      (fun l => sumFin fun h => a i l * (b l h * c h j)) := by
    apply funext; intro l
    rw [← sumFin_const_mul]
  rw [hr]
  apply sumFin_congr; intro l
  apply sumFin_congr; intro h
  exact Int.mul_assoc _ _ _

def matAdd {r c} (a b:Mat r c):Mat r c := fun i j => a i j + b i j
def sub {r c} (a b:Mat r c):Mat r c := fun i j => a i j - b i j
def matT {m n} (a : Mat m n) : Mat n m := fun i j => a j i

theorem matMul_add {m n p} (a:Mat m n) (b c:Mat n p) :
  matMul a (matAdd b c)=matAdd (matMul a b) (matMul a c) := by
  apply funext; intro i; apply funext; intro j
  unfold matMul matAdd
  rw [← sumFin_add]
  apply sumFin_congr; intro h
  exact Int.mul_add _ _ _

theorem matAdd_mul {m n p} (a b:Mat m n) (c:Mat n p) :
  matMul (matAdd a b) c=matAdd (matMul a c) (matMul b c) := by
  apply funext; intro i; apply funext; intro j
  unfold matMul matAdd
  rw [← sumFin_add]
  apply sumFin_congr; intro h
  exact Int.add_mul _ _ _

theorem matT_matMul {m n p} (a:Mat m n) (b:Mat n p) :
  matT (matMul a b)=matMul (matT b) (matT a) := by
  apply funext; intro i; apply funext; intro j
  unfold matT matMul
  apply sumFin_congr; intro h
  exact Int.mul_comm _ _
theorem sumFin_eq_zero_of_forall {n} (f:Fin n→Int) (h:∀i,f i=0) : sumFin f=0 := by
  rw [← sumFin_zero (n:=n)]
  exact sumFin_congr _ _ h

theorem sumFin_eq_single {n} (f:Fin n→Int) (x:Fin n) (h:∀ y, y ≠ x → f y=0) : sumFin f=f x := by
  induction n with
  | zero => exact Fin.elim0 x
  | succ n ih =>
      rw [sumFin_succ]
      cases x using Fin.cases with
      | zero =>
          have ht : sumFin (fun i => f i.succ)=0 := by
            apply sumFin_eq_zero_of_forall
            intro i
            exact h i.succ (Fin.succ_ne_zero i)
          rw [ht]
          omega
      | succ x0 =>
          have h0 : f 0 = 0 := h 0 (fun z => Fin.succ_ne_zero x0 z.symm)
          have ht : sumFin (fun i => f i.succ)=f x0.succ := by
            exact ih (fun i => f i.succ) x0 (fun y hy => h y.succ (fun e => hy (Fin.ext (Nat.succ.inj (congrArg (fun z : Fin (n+1) => z.val) e)))))
          rw [h0, ht]
          omega
def scaleI {n} (s : Int) : Mat n n := fun i j => if i = j then s else 0
def matScale {r c} (s:Int) (a:Mat r c):Mat r c := fun i j => s*a i j

theorem scaleI_mul {n p} (s:Int) (a:Mat n p) :
  matMul (scaleI s) a = matScale s a := by
  apply funext; intro i; apply funext; intro j
  unfold matMul scaleI matScale
  rw [show s * a i j = (if i = i then s else 0) * a i j by simp]
  apply sumFin_eq_single
  intro h hi
  by_cases e : i = h
  · exact False.elim (hi e.symm)
  · simp [e]
def diagMask {n} (m : Fin n -> Bool) : Mat n n := fun i j => if i = j && m i then 1 else 0

theorem diagMask_mul {n p} (m:Fin n→Bool) (a:Mat n p) :
  matMul (diagMask m) a = fun i j => if m i then a i j else 0 := by
  apply funext; intro i; apply funext; intro j
  unfold matMul diagMask
  rw [show (if m i then a i j else 0) = (if i = i && m i then 1 else 0) * a i j by
    by_cases hm : m i = true
    · simp [hm]
    · simp [hm]]
  apply sumFin_eq_single
  intro h hi
  by_cases e : i = h
  · exact False.elim (hi e.symm)
  · simp [e]

theorem mul_diagMask {m n} (a:Mat m n) (mask:Fin n→Bool) :
  matMul a (diagMask mask) = fun i j => if mask j then a i j else 0 := by
  apply funext; intro i; apply funext; intro j
  unfold matMul diagMask
  rw [show (if mask j then a i j else 0) = a i j * (if j = j && mask j then 1 else 0) by
    by_cases hm : mask j = true
    · simp [hm]
    · simp [hm]]
  apply sumFin_eq_single (x:=j)
  intro h hj
  simp [hj]
theorem diagMask_comm_iff_block {n} (m:Fin n→Bool) (a:Mat n n) :
  matMul (diagMask m) a = matMul a (diagMask m) ↔
    ∀ i j, m i ≠ m j → a i j = 0 := by
  constructor
  · intro h i j hne
    rw [diagMask_mul, mul_diagMask] at h
    have hij := congrFun (congrFun h i) j
    cases hi : m i <;> cases hj : m j <;> simp [hi, hj] at hij hne ⊢ <;> omega
  · intro h
    rw [diagMask_mul, mul_diagMask]
    apply funext; intro i; apply funext; intro j
    by_cases heq : m i = m j
    · cases hi : m i <;> cases hj : m j <;> simp [hi, hj] at heq ⊢
    · have hz := h i j heq
      cases hi : m i <;> cases hj : m j <;> omega
theorem mul_scaleI {m n} (a:Mat m n) (s:Int) :
  matMul a (scaleI s) = matScale s a := by
  apply funext; intro i; apply funext; intro j
  unfold matMul scaleI matScale
  rw [show s * a i j = a i j * (if j = j then s else 0) by simp [Int.mul_comm]]
  apply sumFin_eq_single (x:=j)
  intro h hj
  simp [hj]

theorem matSub_mul {m n p} (a b:Mat m n) (c:Mat n p) :
  matMul (sub a b) c = sub (matMul a c) (matMul b c) := by
  apply funext; intro i; apply funext; intro j
  unfold matMul sub
  rw [← sumFin_sub]
  apply sumFin_congr; intro h
  exact Int.sub_mul _ _ _
theorem matMul_sub {m n p} (a:Mat m n) (b c:Mat n p) :
  matMul a (sub b c) = sub (matMul a b) (matMul a c) := by
  apply funext; intro i; apply funext; intro j
  unfold matMul sub
  rw [← sumFin_sub]
  apply sumFin_congr; intro h
  exact Int.mul_sub _ _ _

def matZero (r c:Nat) : Mat r c := fun _ _ => 0

theorem sub_self {r c} (a:Mat r c) : sub a a = matZero r c := by
  apply funext; intro i; apply funext; intro j
  unfold sub matZero
  omega

def pAllow {d k} (u : Mat d k) : Mat d d := matMul u (matT u)
def pNull {d k} (u : Mat d k) (s : Int) : Mat d d := sub (scaleI s) (pAllow u)

theorem pAllow_mul_u {d k} (u:Mat d k) (s:Int)
    (hg : matMul (matT u) u = scaleI s) :
    matMul (pAllow u) u = matScale s u := by
  calc
    matMul (pAllow u) u = matMul u (matMul (matT u) u) := by
      unfold pAllow
      exact matMul_assoc u (matT u) u
    _ = matMul u (scaleI s) := by rw [hg]
    _ = matScale s u := mul_scaleI u s

theorem pNull_mul_u {d k} (u:Mat d k) (s:Int)
    (hg : matMul (matT u) u = scaleI s) :
    matMul (pNull u s) u = matZero d k := by
  calc
    matMul (pNull u s) u = sub (matMul (scaleI s) u) (matMul (pAllow u) u) := by
      unfold pNull
      exact matSub_mul (scaleI s) (pAllow u) u
    _ = sub (matScale s u) (matScale s u) := by rw [scaleI_mul, pAllow_mul_u u s hg]
    _ = matZero d k := sub_self _
theorem matT_involutive {m n} (a:Mat m n) : matT (matT a)=a := rfl

theorem matT_sub {r c} (a b:Mat r c) : matT (sub a b)=sub (matT a) (matT b) := rfl

theorem matT_scaleI {n} (s:Int) : matT (scaleI s : Mat n n)=scaleI s := by
  apply funext; intro i; apply funext; intro j
  unfold matT scaleI
  by_cases h : i=j
  · subst h; simp
  · have h' : ¬ j=i := fun e => h e.symm
    simp [h,h']

theorem matT_zero {r c} : matT (matZero r c)=matZero c r := rfl

theorem pAllow_symmetric {d k} (u:Mat d k) : matT (pAllow u)=pAllow u := by
  unfold pAllow
  rw [matT_matMul]
  rfl

theorem pNull_symmetric {d k} (u:Mat d k) (s:Int) : matT (pNull u s)=pNull u s := by
  unfold pNull
  rw [matT_sub, pAllow_symmetric, matT_scaleI]

theorem uT_mul_pNull {d k} (u:Mat d k) (s:Int)
    (hg : matMul (matT u) u = scaleI s) :
    matMul (matT u) (pNull u s) = matZero k d := by
  have h0 := pNull_mul_u u s hg
  have ht := congrArg matT h0
  rw [matT_matMul, pNull_symmetric, matT_zero] at ht
  rw [← ht]

theorem matScale_mul {m n p} (s:Int) (a:Mat m n) (b:Mat n p) :
  matMul (matScale s a) b = matScale s (matMul a b) := by
  apply funext; intro i; apply funext; intro j
  unfold matMul matScale
  rw [← sumFin_const_mul]
  apply sumFin_congr; intro h
  exact Int.mul_assoc _ _ _

theorem matMul_matScale {m n p} (a:Mat m n) (s:Int) (b:Mat n p) :
  matMul a (matScale s b) = matScale s (matMul a b) := by
  apply funext; intro i; apply funext; intro j
  unfold matMul matScale
  rw [← sumFin_const_mul]
  apply sumFin_congr; intro h
  exact Int.mul_left_comm _ _ _

theorem matMul_zero_left {m n p} (a:Mat n p) : matMul (matZero m n) a = matZero m p := by
  apply funext; intro i; apply funext; intro j
  unfold matMul matZero
  exact sumFin_eq_zero_of_forall _ (fun _ => Int.zero_mul _)

theorem matMul_zero_right {m n p} (a:Mat m n) : matMul a (matZero n p) = matZero m p := by
  apply funext; intro i; apply funext; intro j
  unfold matMul matZero
  exact sumFin_eq_zero_of_forall _ (fun _ => Int.mul_zero _)

theorem matScale_sub {r c} (s:Int) (a b:Mat r c) :
  matScale s (sub a b)=sub (matScale s a) (matScale s b) := by
  apply funext; intro i; apply funext; intro j
  unfold matScale sub
  exact Int.mul_sub _ _ _

theorem matScale_scaleI {n} (s t:Int) :
  matMul (scaleI s) (scaleI t : Mat n n)=scaleI (s*t) := by
  rw [scaleI_mul]
  apply funext; intro i; apply funext; intro j
  unfold matScale scaleI
  by_cases h:i=j <;> simp [h] <;> omega

theorem pNull_mul_pAllow {d k} (u:Mat d k) (s:Int)
    (hg : matMul (matT u) u = scaleI s) :
    matMul (pNull u s) (pAllow u)=matZero d d := by
  calc
    matMul (pNull u s) (pAllow u)
        = matMul (matMul (pNull u s) u) (matT u) := by
          unfold pAllow
          exact (matMul_assoc (pNull u s) u (matT u)).symm
    _ = matMul (matZero d k) (matT u) := by rw [pNull_mul_u u s hg]
    _ = matZero d d := matMul_zero_left _

theorem pAllow_mul_pNull {d k} (u:Mat d k) (s:Int)
    (hg : matMul (matT u) u = scaleI s) :
    matMul (pAllow u) (pNull u s)=matZero d d := by
  have h0 := pNull_mul_pAllow u s hg
  have ht := congrArg matT h0
  rw [matT_matMul, pAllow_symmetric, pNull_symmetric, matT_zero] at ht
  rw [← ht]
theorem sub_zero {r c} (a:Mat r c) : sub a (matZero r c)=a := by
  apply funext; intro i; apply funext; intro j
  unfold sub matZero
  omega

theorem pAllow_scaled_idempotent {d k} (u:Mat d k) (s:Int)
    (hg : matMul (matT u) u = scaleI s) :
    matMul (pAllow u) (pAllow u)=matScale s (pAllow u) := by
  calc
    matMul (pAllow u) (pAllow u)
        = matMul (matMul (pAllow u) u) (matT u) := by
          unfold pAllow
          exact (matMul_assoc (pAllow u) u (matT u)).symm
    _ = matMul (matScale s u) (matT u) := by rw [pAllow_mul_u u s hg]
    _ = matScale s (matMul u (matT u)) := matScale_mul s u (matT u)
    _ = matScale s (pAllow u) := rfl

theorem pNull_scaled_idempotent {d k} (u:Mat d k) (s:Int)
    (hg : matMul (matT u) u = scaleI s) :
    matMul (pNull u s) (pNull u s)=matScale s (pNull u s) := by
  calc
    matMul (pNull u s) (pNull u s)
        = sub (matMul (pNull u s) (scaleI s)) (matMul (pNull u s) (pAllow u)) := by
          unfold pNull
          exact matMul_sub (pNull u s) (scaleI s) (pAllow u)
    _ = sub (matScale s (pNull u s)) (matZero d d) := by
          rw [mul_scaleI, pNull_mul_pAllow u s hg]
    _ = matScale s (pNull u s) := sub_zero _
theorem pNull_mul_pAllow_update {d k p} (u:Mat d k) (s:Int)
    (hg : matMul (matT u) u = scaleI s) (upd:Mat d p) :
    matMul (pNull u s) (matMul (pAllow u) upd)=matZero d p := by
  rw [← matMul_assoc, pNull_mul_pAllow u s hg]
  exact matMul_zero_left upd

theorem pAllow_mul_pNull_update {d k p} (u:Mat d k) (s:Int)
    (hg : matMul (matT u) u = scaleI s) (upd:Mat d p) :
    matMul (pAllow u) (matMul (pNull u s) upd)=matZero d p := by
  rw [← matMul_assoc, pAllow_mul_pNull u s hg]
  exact matMul_zero_left upd

theorem uT_mul_pNull_mul {d k} (u:Mat d k) (s:Int)
    (hg : matMul (matT u) u = scaleI s) (m:Mat d d) :
    matMul (matT u) (matMul (pNull u s) m)=matZero k d := by
  rw [← matMul_assoc, uT_mul_pNull u s hg]
  exact matMul_zero_left m

theorem commutator_pull_through {d k p} (u:Mat d k) (s:Int)
    (hg : matMul (matT u) u = scaleI s) (m:Mat d d) (upd:Mat d p) :
    matMul (matT u) (matMul m (matMul (pNull u s) upd)) =
      matMul (matMul (matT u)
        (sub (matMul m (pNull u s)) (matMul (pNull u s) m))) upd := by
  symm
  calc
    matMul (matMul (matT u)
        (sub (matMul m (pNull u s)) (matMul (pNull u s) m))) upd
      = matMul (sub (matMul (matT u) (matMul m (pNull u s)))
          (matMul (matT u) (matMul (pNull u s) m))) upd := by
        rw [matMul_sub]
    _ = matMul (matMul (matT u) (matMul m (pNull u s))) upd := by
        rw [uT_mul_pNull_mul u s hg m]
        rw [sub_zero]
    _ = matMul (matT u) (matMul (matMul m (pNull u s)) upd) :=
        matMul_assoc (matT u) (matMul m (pNull u s)) upd
    _ = matMul (matT u) (matMul m (matMul (pNull u s) upd)) := by
        rw [matMul_assoc m (pNull u s) upd]
theorem matScale_one {r c} (a:Mat r c) : matScale 1 a=a := by
  apply funext; intro i; apply funext; intro j
  unfold matScale
  simp

theorem sub_eq_zero_implies_eq {r c} {a b:Mat r c} (h:sub a b=matZero r c) : a=b := by
  apply funext; intro i; apply funext; intro j
  have hij := congrFun (congrFun h i) j
  unfold sub matZero at hij
  omega

theorem matScale_cancel {r c} {s:Int} (hs:s ≠ 0) {a b:Mat r c}
    (h:matScale s a=matScale s b) : a=b := by
  apply funext; intro i; apply funext; intro j
  have hij := congrFun (congrFun h i) j
  unfold matScale at hij
  exact Int.eq_of_mul_eq_mul_left hs hij

theorem diagMask_symmetric {n} (m:Fin n→Bool) : matT (diagMask m)=diagMask m := by
  apply funext; intro i; apply funext; intro j
  unfold matT diagMask
  by_cases hij : i=j
  · subst hij; simp
  · have hji : ¬ j=i := fun e => hij e.symm
    simp [hij,hji]

theorem zero_mul_any {m n p} (a:Mat n p) : matMul (matZero m n) a=matZero m p := matMul_zero_left a
theorem any_mul_zero {m n p} (a:Mat m n) : matMul a (matZero n p)=matZero m p := matMul_zero_right a

theorem matMul_eq_zero_left_of_zero {m n p} {a:Mat m n} {b:Mat n p}
    (h:a=matZero m n) : matMul a b=matZero m p := by
  rw [h]; exact matMul_zero_left b

theorem matMul_eq_zero_right_of_zero {m n p} {a:Mat m n} {b:Mat n p}
    (h:b=matZero n p) : matMul a b=matZero m p := by
  rw [h]; exact matMul_zero_right a

theorem diagMask_commutes_pNull_of_pAllow {d k} (mask:Fin d→Bool) (u:Mat d k) (s:Int)
    (hcomm:matMul (diagMask mask) (pAllow u)=matMul (pAllow u) (diagMask mask)) :
    matMul (diagMask mask) (pNull u s)=matMul (pNull u s) (diagMask mask) := by
  calc
    matMul (diagMask mask) (pNull u s)
        = sub (matMul (diagMask mask) (scaleI s)) (matMul (diagMask mask) (pAllow u)) := by
          unfold pNull
          exact matMul_sub (diagMask mask) (scaleI s) (pAllow u)
    _ = sub (matScale s (diagMask mask)) (matMul (pAllow u) (diagMask mask)) := by
          rw [mul_scaleI, hcomm]
    _ = sub (matMul (scaleI s) (diagMask mask)) (matMul (pAllow u) (diagMask mask)) := by
          rw [scaleI_mul]
    _ = matMul (sub (scaleI s) (pAllow u)) (diagMask mask) := by
          exact (matSub_mul (scaleI s) (pAllow u) (diagMask mask)).symm
    _ = matMul (pNull u s) (diagMask mask) := rfl
theorem uT_mul_pNull_update {d k p} (u:Mat d k) (s:Int)
    (hg : matMul (matT u) u = scaleI s) (upd:Mat d p) :
    matMul (matT u) (matMul (pNull u s) upd)=matZero k p := by
  rw [← matMul_assoc, uT_mul_pNull u s hg]
  exact matMul_zero_left upd

theorem repaired_diagMask_left_zero_leak {d k p} (u : Mat d k) (s : Int)
    (hg : matMul (matT u) u = scaleI s) (mask : Fin d → Bool) (upd : Mat d p) :
    matMul (matT u) (matMul (pNull u s) (matMul (diagMask mask) upd)) = matZero k p :=
  uT_mul_pNull_update u s hg (matMul (diagMask mask) upd)

theorem repaired_diagMask_right_zero_leak {p d k} (u : Mat d k) (s : Int)
    (hg : matMul (matT u) u = scaleI s) (mask : Fin d → Bool) (upd : Mat p d) :
    matMul (matMul (matMul upd (diagMask mask)) (pNull u s)) u = matZero p k := by
  rw [matMul_assoc, pNull_mul_u u s hg]
  exact matMul_zero_right (matMul upd (diagMask mask))

theorem leakage_zero_of_diagMask_commutes {d k p} (u:Mat d k) (s:Int)
    (hg : matMul (matT u) u = scaleI s) (mask:Fin d→Bool)
    (hcomm:matMul (diagMask mask) (pAllow u)=matMul (pAllow u) (diagMask mask))
    (upd:Mat d p) :
    matMul (matT u) (matMul (diagMask mask) (matMul (pNull u s) upd))=matZero k p := by
  have hn := diagMask_commutes_pNull_of_pAllow mask u s hcomm
  calc
    matMul (matT u) (matMul (diagMask mask) (matMul (pNull u s) upd))
      = matMul (matT u) (matMul (matMul (diagMask mask) (pNull u s)) upd) := by
        exact congrArg (matMul (matT u)) (matMul_assoc (diagMask mask) (pNull u s) upd).symm
    _ = matMul (matT u) (matMul (matMul (pNull u s) (diagMask mask)) upd) := by
        rw [hn]
    _ = matMul (matT u) (matMul (pNull u s) (matMul (diagMask mask) upd)) := by
        exact congrArg (matMul (matT u)) (matMul_assoc (pNull u s) (diagMask mask) upd)
    _ = matZero k p := uT_mul_pNull_update u s hg (matMul (diagMask mask) upd)
theorem expand_null_left_zero {d} (x a:Mat d d) (s:Int)
    (h:matMul x (sub (scaleI s) a)=matZero d d) :
    matScale s x=matMul x a := by
  have hexpand : matMul x (sub (scaleI s) a)
      = sub (matMul x (scaleI s)) (matMul x a) :=
    matMul_sub x (scaleI s) a
  rw [hexpand] at h
  have heq := sub_eq_zero_implies_eq h
  rw [mul_scaleI] at heq
  exact heq

theorem expand_null_right_zero {d} (y a:Mat d d) (s:Int)
    (h:matMul (sub (scaleI s) a) y=matZero d d) :
    matScale s y=matMul a y := by
  have hexpand : matMul (sub (scaleI s) a) y
      = sub (matMul (scaleI s) y) (matMul a y) :=
    matSub_mul (scaleI s) a y
  rw [hexpand] at h
  have heq := sub_eq_zero_implies_eq h
  rw [scaleI_mul] at heq
  exact heq
theorem diagMask_commutes_of_leakage_zero {d k} (u:Mat d k) (s:Int)
    (hs : s ≠ 0) (mask:Fin d→Bool)
    (hleak : ∀ upd : Mat d d,
      matMul (matT u) (matMul (diagMask mask) (matMul (pNull u s) upd))=matZero k d) :
    matMul (diagMask mask) (pAllow u)=matMul (pAllow u) (diagMask mask) := by
  let mm := diagMask mask
  let aa := pAllow u
  let nn := pNull u s
  have hz : matMul (matT u) (matMul mm nn)=matZero k d := by
    have h0 := hleak (scaleI 1)
    rw [mul_scaleI, matScale_one] at h0
    exact h0
  have haa_mn : matMul aa (matMul mm nn)=matZero d d := by
    calc
      matMul aa (matMul mm nn)
        = matMul u (matMul (matT u) (matMul mm nn)) := by
          show matMul (matMul u (matT u)) (matMul mm nn) =
            matMul u (matMul (matT u) (matMul mm nn))
          exact matMul_assoc u (matT u) (matMul mm nn)
      _ = matMul u (matZero k d) := by rw [hz]
      _ = matZero d d := matMul_zero_right u
  have htranspose := congrArg matT haa_mn
  rw [matT_matMul, matT_zero] at htranspose
  have hnn_ma_assoc : matMul nn (matMul mm aa)=matZero d d := by
    rw [matT_matMul, diagMask_symmetric, pNull_symmetric, pAllow_symmetric] at htranspose
    -- htranspose is now (nn * mm) * aa = 0
    rw [← matMul_assoc]
    exact htranspose
  have haa_mn' : matMul (matMul aa mm) nn=matZero d d := by
    rw [matMul_assoc]
    exact haa_mn
  have eleft : matScale s (matMul aa mm)=matMul (matMul aa mm) aa := by
    exact expand_null_left_zero (matMul aa mm) aa s haa_mn'
  have eright : matScale s (matMul mm aa)=matMul aa (matMul mm aa) := by
    exact expand_null_right_zero (matMul mm aa) aa s hnn_ma_assoc
  have hscaled : matScale s (matMul aa mm)=matScale s (matMul mm aa) := by
    calc
      matScale s (matMul aa mm)=matMul (matMul aa mm) aa := eleft
      _ = matMul aa (matMul mm aa) := matMul_assoc aa mm aa
      _ = matScale s (matMul mm aa) := eright.symm
  have hcore := matScale_cancel hs hscaled
  show matMul mm aa = matMul aa mm
  exact hcore.symm
theorem leakage_zero_iff_diagMask_commutes {d k} (u:Mat d k) (s:Int)
    (hg : matMul (matT u) u = scaleI s) (hs : s ≠ 0) (mask:Fin d→Bool) :
    (∀ upd : Mat d d,
      matMul (matT u) (matMul (diagMask mask) (matMul (pNull u s) upd))=matZero k d) ↔
    matMul (diagMask mask) (pAllow u)=matMul (pAllow u) (diagMask mask) := by
  constructor
  · exact diagMask_commutes_of_leakage_zero u s hs mask
  · intro hcomm upd
    exact leakage_zero_of_diagMask_commutes u s hg mask hcomm upd
theorem sumFin_pair_succ {n} (f:Fin (n+1)→Fin (n+1)→Int) :
    sumFin (fun i=>sumFin (fun j=>f i j)) =
      f 0 0 + sumFin (fun j=>f 0 j.succ) +
        sumFin (fun i=>f i.succ 0) +
        sumFin (fun i=>sumFin (fun j=>f i.succ j.succ)) := by
  rw [sumFin_succ]
  rw [sumFin_succ (f:=fun j=>f 0 j)]
  have htail : sumFin (fun i => sumFin (fun j => f i.succ j)) =
      sumFin (fun i => f i.succ 0) + sumFin (fun i=>sumFin (fun j=>f i.succ j.succ)) := by
    rw [← sumFin_add]
    apply sumFin_congr
    intro i
    exact sumFin_succ (fun j=>f i.succ j)
  rw [htail]
  omega

theorem sumFin_squares_nonneg {n} (x:Fin n→Int) : 0 ≤ sumFin (fun i=>x i*x i) := by
  induction n with
  | zero => change 0 ≤ 0; omega
  | succ n ih =>
      rw [sumFin_succ]
      have hs : 0 ≤ x 0 * x 0 := by
        have hpow := Int.sq_nonneg (x 0)
        have heq : x 0 ^ 2 = x 0*x 0 := by rw [Int.pow_succ, Int.pow_one]
        rw [heq] at hpow
        exact hpow
      exact Int.add_nonneg hs (ih _)
theorem diagMask_idempotent {n} (m:Fin n→Bool) :
    matMul (diagMask m) (diagMask m)=diagMask m := by
  rw [diagMask_mul]
  apply funext; intro i; apply funext; intro j
  unfold diagMask
  by_cases hij : i=j
  · subst hij
    by_cases hm : m i = true <;> simp [hm]
  · simp [hij]

def hadamardMask {r c} (m : Fin r -> Fin c -> Bool) (x : Mat r c) : Mat r c :=
  fun i j => if m i j then x i j else 0

theorem hadamardMask_idempotent {r c} (m:Fin r→Fin c→Bool) (x:Mat r c) :
    hadamardMask m (hadamardMask m x)=hadamardMask m x := by
  apply funext; intro i; apply funext; intro j
  unfold hadamardMask
  by_cases h : m i j = true <;> simp [h]

theorem hadamardMask_symmetric {n} (m:Fin n→Fin n→Bool) (x:Mat n n)
    (hm:∀ i j, m i j=m j i) (hx:matT x=x) :
    matT (hadamardMask m x)=hadamardMask m x := by
  apply funext; intro i; apply funext; intro j
  unfold matT hadamardMask
  rw [hm j i]
  have hxij : x j i=x i j := by
    have h := congrFun (congrFun hx i) j
    unfold matT at h
    exact h
  rw [hxij]

theorem repaired_hadamard_left_zero_leak {d k p} (u : Mat d k) (s : Int)
    (hg : matMul (matT u) u = scaleI s) (m : Fin d → Fin p → Bool) (upd : Mat d p) :
    matMul (matT u) (matMul (pNull u s) (hadamardMask m upd)) = matZero k p :=
  uT_mul_pNull_update u s hg (hadamardMask m upd)

theorem repaired_hadamard_right_zero_leak {p d k} (u : Mat d k) (s : Int)
    (hg : matMul (matT u) u = scaleI s) (m : Fin p → Fin d → Bool) (upd : Mat p d) :
    matMul (matMul (hadamardMask m upd) (pNull u s)) u = matZero p k := by
  rw [matMul_assoc, pNull_mul_u u s hg]
  exact matMul_zero_right (hadamardMask m upd)


def zeroMask (r c:Nat) : Fin r→Fin c→Bool := fun _ _=>false

theorem zero_mask_erases {r c} (x:Mat r c) :
    hadamardMask (zeroMask r c) x=matZero r c := by
  apply funext; intro i; apply funext; intro j
  rfl

theorem disjoint_mask_erases {r c} (m:Fin r→Fin c→Bool) (x:Mat r c)
    (h:∀ i j, m i j=true → x i j=0) :
    hadamardMask m x=matZero r c := by
  apply funext; intro i; apply funext; intro j
  unfold hadamardMask matZero
  by_cases hm : m i j=true
  · simp [hm,h i j hm]
  · simp [hm]
def maskCount {n} (m:Fin n→Bool) : Nat :=
  Fin.foldr n (fun i acc => (if m i then 1 else 0)+acc) 0

def maskBudgetOk {n} (m:Fin n→Bool) (totalWeights:Nat) : Prop :=
  0 < totalWeights ∧ 2000 * maskCount m < totalWeights

def elemMaskCount {r c : Nat} (m : Fin r → Fin c → Bool) : Nat :=
  Fin.foldr r (fun i acc => maskCount (m i) + acc) 0

def elemMaskBudgetOk {r c : Nat} (m : Fin r → Fin c → Bool) : Prop :=
  0 < r*c ∧ 2000 * elemMaskCount m < r*c

theorem maskCount_le_card {n} (m:Fin n→Bool) : maskCount m ≤ n := by
  induction n with
  | zero => exact Nat.zero_le 0
  | succ n ih =>
      unfold maskCount
      rw [Fin.foldr_succ]
      have htail : Fin.foldr n (fun i acc => (if m i.succ then 1 else 0)+acc) 0 ≤ n := by
        exact ih (fun i=>m i.succ)
      by_cases h0 : m 0 = true
      · simp [h0]
        omega
      · simp [h0]
        omega

theorem elemMaskCount_le_area {r c} (m : Fin r → Fin c → Bool) :
    elemMaskCount m ≤ r*c := by
  induction r with
  | zero => exact Nat.zero_le _
  | succ r ih =>
      unfold elemMaskCount
      rw [Fin.foldr_succ]
      have hrow := maskCount_le_card (m 0)
      have htail : Fin.foldr r (fun i acc => maskCount (m i.succ) + acc) 0 ≤ r*c :=
        ih (fun i => m i.succ)
      rw [Nat.succ_mul]
      omega

theorem elemMaskBudgetOk_of_at_most_eight {m : Fin 128 → Fin 128 → Bool}
    (h : elemMaskCount m ≤ 8) : elemMaskBudgetOk m := by
  unfold elemMaskBudgetOk
  constructor
  · decide
  · omega

theorem budget_boundary_eq_005pct_rejected : ¬ (2000 * 1 < 2000) := by
  decide

theorem budget_boundary_1_of_2001_passes : 0 < 2001 ∧ 2000 * 1 < 2001 := by
  decide

theorem budget_boundary_8_of_16384_passes : 0 < 128*128 ∧ 2000*8 < 128*128 := by
  decide

theorem budget_boundary_9_of_16384_rejected : ¬ (2000*9 < 128*128) := by
  decide
theorem matScale_zero {r c} (s:Int) : matScale s (matZero r c)=matZero r c := by
  apply funext; intro i; apply funext; intro j
  unfold matScale matZero
  simp

theorem pAllow_update_zero_of_null {d k p} (u:Mat d k) (upd:Mat d p)
    (h:matMul (matT u) upd=matZero k p) :
    matMul (pAllow u) upd=matZero d p := by
  calc
    matMul (pAllow u) upd = matMul u (matMul (matT u) upd) := by
      unfold pAllow
      exact matMul_assoc u (matT u) upd
    _ = matMul u (matZero k p) := by rw [h]
    _ = matZero d p := matMul_zero_right u

theorem pNull_update_eq_scale_of_null {d k p} (u:Mat d k) (s:Int) (upd:Mat d p)
    (h:matMul (matT u) upd=matZero k p) :
    matMul (pNull u s) upd=matScale s upd := by
  calc
    matMul (pNull u s) upd
      = sub (matMul (scaleI s) upd) (matMul (pAllow u) upd) := by
        unfold pNull
        exact matSub_mul (scaleI s) (pAllow u) upd
    _ = sub (matScale s upd) (matZero d p) := by
        rw [scaleI_mul, pAllow_update_zero_of_null u upd h]
    _ = matScale s upd := sub_zero _

def frobSq {r c} (x:Mat r c) : Int :=
  sumFin (fun i=>sumFin (fun j=>(x i j)^2))

theorem frobSq_zero {r c} : frobSq (matZero r c)=0 := by
  unfold frobSq matZero
  apply sumFin_eq_zero_of_forall
  intro i
  apply sumFin_eq_zero_of_forall
  intro j
  simp

theorem frobSq_matScale {r c} (s:Int) (x:Mat r c) :
    frobSq (matScale s x)=s^2*frobSq x := by
  unfold frobSq matScale
  rw [← sumFin_const_mul]
  apply sumFin_congr
  intro i
  rw [← sumFin_const_mul]
  apply sumFin_congr
  intro j
  exact int_sq_mul _ _

def frobDot {r c} (a b : Mat r c) : Int :=
  sumFin fun i => sumFin fun j => a i j * b i j

def trace {p} (a : Mat p p) : Int :=
  sumFin fun j => a j j

theorem frobDot_eq_trace {r c} (a b : Mat r c) :
    frobDot a b = trace (matMul (matT a) b) := by
  unfold frobDot trace matMul matT
  exact sumFin_swap _

theorem trace_zero {p} : trace (matZero p p)=0 := by
  unfold trace matZero
  exact sumFin_zero

theorem sumFin_sq_add_distrib {n} (f g:Fin n→Int) :
    sumFin (fun i=>(f i+g i)^2) =
      sumFin (fun i=>f i^2)+sumFin (fun i=>g i^2)+2*sumFin (fun i=>f i*g i) := by
  calc
    sumFin (fun i=>(f i+g i)^2)
        = sumFin (fun i=>f i^2+(g i^2+2*(f i*g i))) := by
          apply sumFin_congr
          intro i
          have h := int_sq_add (f i) (g i)
          omega
    _ = sumFin (fun i=>f i^2)+sumFin (fun i=>g i^2)+2*sumFin (fun i=>f i*g i) := by
          rw [sumFin_add, sumFin_add, sumFin_const_mul]
          omega

theorem sumFin2_sq_add_distrib {r c} (f g:Fin r→Fin c→Int) :
    sumFin (fun i=>sumFin (fun j=>(f i j+g i j)^2)) =
      sumFin (fun i=>sumFin (fun j=>f i j^2)) +
      sumFin (fun i=>sumFin (fun j=>g i j^2)) +
      2*sumFin (fun i=>sumFin (fun j=>f i j*g i j)) := by
  calc
    sumFin (fun i=>sumFin (fun j=>(f i j+g i j)^2))
        = sumFin (fun i=>
            sumFin (fun j=>f i j^2)+sumFin (fun j=>g i j^2)+
              2*sumFin (fun j=>f i j*g i j)) := by
          apply sumFin_congr
          intro i
          exact sumFin_sq_add_distrib (f i) (g i)
    _ = sumFin (fun i=>sumFin (fun j=>f i j^2)) +
        sumFin (fun i=>sumFin (fun j=>g i j^2)) +
        2*sumFin (fun i=>sumFin (fun j=>f i j*g i j)) := by
          rw [sumFin_add, sumFin_add, sumFin_const_mul]

theorem frobSq_add {r c} (a b : Mat r c) :
    frobSq (matAdd a b) = frobSq a + frobSq b + 2*frobDot a b := by
  unfold frobSq matAdd frobDot
  exact sumFin2_sq_add_distrib a b

theorem frobSq_add_zero {r c} (x:Mat r c) : frobSq x + 0 = frobSq x := by omega

theorem projector_energy_split_of_null {d k p} (u:Mat d k) (s:Int) (upd:Mat d p)
    (h:matMul (matT u) upd=matZero k p) :
    s^2*frobSq upd = frobSq (matMul (pNull u s) upd) + frobSq (matMul (pAllow u) upd) := by
  rw [pNull_update_eq_scale_of_null u s upd h, pAllow_update_zero_of_null u upd h]
  rw [frobSq_matScale, frobSq_zero]
  omega

theorem projector_energy_split {d k p} (u : Mat d k) (s : Int)
    (hg : matMul (matT u) u = scaleI s) (upd : Mat d p) :
    s ^ 2 * frobSq upd =
      frobSq (matMul (pNull u s) upd) + frobSq (matMul (pAllow u) upd) := by
  have hmatrix :
      matAdd (matMul (pNull u s) upd) (matMul (pAllow u) upd) = matScale s upd := by
    calc
      matAdd (matMul (pNull u s) upd) (matMul (pAllow u) upd)
          = matMul (matAdd (pNull u s) (pAllow u)) upd :=
            (matAdd_mul (pNull u s) (pAllow u) upd).symm
      _ = matMul (scaleI s) upd := by
            apply congrArg (fun z => matMul z upd)
            apply funext; intro i
            apply funext; intro j
            unfold matAdd pNull sub
            exact Int.sub_add_cancel _ _
      _ = matScale s upd := scaleI_mul s upd
  have hsum :=
    frobSq_add (matMul (pNull u s) upd) (matMul (pAllow u) upd)
  rw [hmatrix, frobSq_matScale] at hsum
  have hcrossmat :
      matMul (matT (matMul (pNull u s) upd)) (matMul (pAllow u) upd) = matZero p p := by
    calc
      matMul (matT (matMul (pNull u s) upd)) (matMul (pAllow u) upd)
          = matMul (matMul (matT upd) (matT (pNull u s))) (matMul (pAllow u) upd) := by
            rw [matT_matMul]
      _ = matMul (matMul (matT upd) (pNull u s)) (matMul (pAllow u) upd) := by
            rw [pNull_symmetric]
      _ = matMul (matT upd) (matMul (pNull u s) (matMul (pAllow u) upd)) :=
            matMul_assoc (matT upd) (pNull u s) (matMul (pAllow u) upd)
      _ = matMul (matT upd) (matZero d p) := by
            rw [pNull_mul_pAllow_update u s hg upd]
      _ = matZero p p := matMul_zero_right (matT upd)
  have hcross :
      frobDot (matMul (pNull u s) upd) (matMul (pAllow u) upd) = 0 := by
    rw [frobDot_eq_trace, hcrossmat]
    exact trace_zero
  rw [hcross] at hsum
  omega

theorem projector_energy_split_hadamard {d k p} (u : Mat d k) (s : Int)
    (hg : matMul (matT u) u = scaleI s) (m : Fin d → Fin p → Bool) (upd : Mat d p) :
    s ^ 2 * frobSq (hadamardMask m upd) =
      frobSq (matMul (pNull u s) (hadamardMask m upd)) +
      frobSq (matMul (pAllow u) (hadamardMask m upd)) :=
  projector_energy_split u s hg (hadamardMask m upd)
theorem sumFin_nonneg {n} (f:Fin n→Int) (h:∀i,0≤f i) : 0≤sumFin f := by
  induction n with
  | zero => change 0≤0; omega
  | succ n ih =>
      rw [sumFin_succ]
      exact Int.add_nonneg (h 0) (ih _ (fun i=>h i.succ))

theorem sumFin_sq_nonneg {n} (f:Fin n→Int) : 0≤sumFin (fun i=>f i^2) := by
  apply sumFin_nonneg
  intro i
  exact Int.sq_nonneg (f i)

theorem sumFin_centered_squares {n} (a:Int) (x:Fin n→Int) :
    sumFin (fun i=>(a-x i)^2) =
      (n:Int)*a^2 - 2*a*sumFin x + sumFin (fun i=>x i^2) := by
  induction n with
  | zero =>
      simp [sumFin]
  | succ n ih =>
      rw [sumFin_succ, sumFin_succ (f:=x), sumFin_succ (f:=fun i=>x i^2)]
      rw [ih (fun i=>x i.succ)]
      rw [int_sq_sub]
      have hcast:((n+1:Nat):Int)=(n:Int)+1 := by omega
      rw [hcast, Int.add_mul, Int.one_mul, Int.mul_add]
      simp only [Int.mul_assoc]
      omega

theorem variance_identity {n} (x:Fin n→Int) :
    sumFin (fun i=>sumFin (fun j=>(x i-x j)^2)) =
      2*((n:Int)*sumFin (fun i=>x i^2) - (sumFin x)^2) := by
  induction n with
  | zero =>
      simp [sumFin]
  | succ n ih =>
      rw [sumFin_pair_succ]
      have hrow := sumFin_centered_squares (x 0) (fun i=>x i.succ)
      have hcol : sumFin (fun i => (x i.succ - x 0)^2) =
          sumFin (fun i => (x 0 - x i.succ)^2) := by
        apply sumFin_congr
        intro i
        exact int_sq_sub_swap _ _
      rw [hcol, hrow]
      rw [ih (fun i=>x i.succ)]
      rw [sumFin_succ (f:=x), sumFin_succ (f:=fun i=>x i^2)]
      rw [int_sq_sub, int_sq_add]
      rw [int_sq_eq_mul]
      have hcast:((n+1:Nat):Int)=(n:Int)+1 := by omega
      rw [hcast, Int.add_mul, Int.one_mul, Int.mul_add]
      simp only [Int.mul_assoc]
      omega

theorem pair_variance_nonneg {n} (x:Fin n→Int) :
    0≤sumFin (fun i=>sumFin (fun j=>(x i-x j)^2)) := by
  apply sumFin_nonneg
  intro i
  apply sumFin_nonneg
  intro j
  exact Int.sq_nonneg _

theorem pr_cauchy_schwarz {n} (x:Fin n→Int) :
    (sumFin x)^2 ≤ (n:Int)*sumFin (fun i=>x i^2) := by
  have hn := pair_variance_nonneg x
  rw [variance_identity x] at hn
  omega

def prNum {n} (x:Fin n→Int) : Int := (sumFin x)^2
def prDen {n} (x:Fin n→Int) : Int := sumFin (fun i=>x i^2)

theorem prNum_le_dim_mul_prDen {n} (x:Fin n→Int) :
    prNum x ≤ (n:Int)*prDen x := pr_cauchy_schwarz x

theorem prDen_nonneg {n} (x:Fin n→Int) : 0≤prDen x := sumFin_sq_nonneg x

theorem sumFin_const {n} (a:Int) : sumFin (fun _:Fin n=>a)=(n:Int)*a := by
  induction n with
  | zero => simp [sumFin]
  | succ n ih =>
      rw [sumFin_succ, ih]
      have hcast:((n+1:Nat):Int)=(n:Int)+1 := by omega
      rw [hcast, Int.add_mul]
      omega

theorem constant_pr_equality {n} (c:Int) :
    prNum (fun _:Fin n=>c)=(n:Int)*prDen (fun _:Fin n=>c) := by
  unfold prNum prDen
  rw [sumFin_const c, sumFin_const (c^2)]
  exact int_sq_mul_self _ _

theorem constant_positive_pr_ratio_well_defined {n} (hn : 0 < n) (c : Int) (hc : 0 < c) :
    0 < prDen (fun _ : Fin n => c) ∧
      prNum (fun _ : Fin n => c) = (n : Int) * prDen (fun _ : Fin n => c) := by
  constructor
  · unfold prDen
    rw [sumFin_const]
    have hn' : 0 < (n : Int) := by omega
    have hc2 : 0 < c^2 := by
      rw [int_sq_eq_mul]
      exact Int.mul_pos hc hc
    exact Int.mul_pos hn' hc2
  · exact constant_pr_equality c

def diagVec {n} (v:Fin n→Int) : Mat n n :=
  fun i j => if i=j then v i else 0

theorem diagVec_transpose {n} (v:Fin n→Int) : matT (diagVec v)=diagVec v := by
  apply funext; intro i; apply funext; intro j
  unfold matT diagVec
  by_cases h:i=j
  · subst h; simp
  · have h' : ¬j=i := fun e => h e.symm
    simp [h,h']

theorem diagVec_mul_diagVec {n} (v w:Fin n→Int) :
    matMul (diagVec v) (diagVec w)=diagVec (fun i=>v i*w i) := by
  apply funext; intro i; apply funext; intro j
  unfold matMul diagVec
  by_cases hij : i=j
  · subst hij
    rw [show (if i=i then (fun i => v i*w i) i else 0) = v i*w i by simp]
    rw [show v i*w i = (if i=i then v i else 0)*(if i=i then w i else 0) by simp]
    apply sumFin_eq_single (x:=i)
    intro h hi
    simp [hi]
  · have hzero : ∀ h:Fin n, (if i=h then v i else 0)*(if h=j then w h else 0)=0 := by
      intro h
      by_cases e1:i=h
      · have e2 : h≠j := fun hj => hij (e1.trans hj)
        simp [e2]
      · simp [e1]
    rw [sumFin_eq_zero_of_forall _ hzero]
    simp [hij]

theorem diagVec_covariance_sandwich {n} (w sigma:Fin n→Int) :
    matMul (diagVec w) (matMul (diagVec sigma) (matT (diagVec w))) =
      diagVec (fun i=>w i*sigma i*w i) := by
  rw [diagVec_transpose, ← matMul_assoc, diagVec_mul_diagVec, diagVec_mul_diagVec]
theorem whitened_scales_update {d p} (w sigma:Mat d d) (c:Int)
    (h:matMul w (matMul sigma (matT w))=scaleI c) (upd:Mat d p) :
    matMul (matMul w (matMul sigma (matT w))) upd=matScale c upd := by
  rw [h]
  exact scaleI_mul c upd

def colVec {d} (v:Fin d→Int) : Mat d 1 := fun i _=>v i

def vecEntry {d} (v:Fin d→Int) (i:Fin d) : Int := v i

theorem whitened_scales_column {d} (w sigma:Mat d d) (c:Int)
    (h:matMul w (matMul sigma (matT w))=scaleI c) (v:Fin d→Int) :
    matMul (matMul w (matMul sigma (matT w))) (colVec v)=matScale c (colVec v) :=
  whitened_scales_update w sigma c h (colVec v)
def witnessU4 : Mat 4 1 := fun _ _=>1

theorem fin1_eq_zero (i:Fin 1) : i=0 := Fin.ext (by omega)

theorem witnessU4_gram : matMul (matT witnessU4) witnessU4=scaleI 4 := by
  apply funext; intro i
  apply funext; intro j
  have hi:i=0 := fin1_eq_zero i
  have hj:j=0 := fin1_eq_zero j
  subst hi; subst hj
  rfl
def firstMask4 : Fin 4→Bool := fun i=>if i=0 then true else false

def colE0 : Mat 4 1 := fun i _=>if i=0 then 1 else 0

def colE1 : Mat 4 1 := fun i _=>if i=1 then 1 else 0

def colE0MinusE1 : Mat 4 1 := sub colE0 colE1

def oneByOne (a:Int) : Mat 1 1 := fun _ _=>a

theorem witness_pure_leak_zero :
    matMul (matT witnessU4) (matMul (pNull witnessU4 4) colE0)=matZero 1 1 := by
  apply funext; intro i
  apply funext; intro j
  have hi:i=0 := fin1_eq_zero i
  have hj:j=0 := fin1_eq_zero j
  subst hi; subst hj
  rfl

theorem witness_naive_leak_three :
    matMul (matT witnessU4)
      (matMul (diagMask firstMask4) (matMul (pNull witnessU4 4) colE0))=oneByOne 3 := by
  apply funext; intro i
  apply funext; intro j
  have hi:i=0 := fin1_eq_zero i
  have hj:j=0 := fin1_eq_zero j
  subst hi; subst hj
  rfl

theorem witness_full_difference_energy :
    frobSq (matMul (pNull witnessU4 4) colE0MinusE1)=32 := by
  rfl

theorem witness_first_row_clip_energy :
    frobSq (matMul (diagMask firstMask4) (matMul (pNull witnessU4 4) colE0MinusE1))=16 := by
  decide

theorem witness_first_row_repaired_clip_energy :
    frobSq (matMul (pNull witnessU4 4) (matMul (diagMask firstMask4) colE0MinusE1))=12 := by
  decide

theorem witness_first_row_repaired_clip_energy_lt_full : 12 < 32 := by
  decide

theorem witness_naive_post_mask_leak_nonzero :
    matMul (matT witnessU4)
      (matMul (diagMask firstMask4)
        (matMul (pNull witnessU4 4) colE0MinusE1))=oneByOne 4 ∧
      oneByOne 4 ≠ matZero 1 1 := by
  constructor
  · apply funext; intro i
    apply funext; intro j
    have hi:i=0 := fin1_eq_zero i
    have hj:j=0 := fin1_eq_zero j
    subst hi; subst hj
    rfl
  · intro h
    have h00 := congrFun (congrFun h 0) 0
    unfold oneByOne matZero at h00
    omega

theorem witness_repaired_post_mask_leak_zero :
    matMul (matT witnessU4)
      (matMul (pNull witnessU4 4)
        (matMul (diagMask firstMask4) colE0MinusE1))=matZero 1 1 :=
  repaired_diagMask_left_zero_leak witnessU4 4 witnessU4_gram firstMask4 colE0MinusE1

def sigma4 (i : Fin 4) : Int := if i.val % 2 = 0 then 16 else 1

def gains4 (i : Fin 4) : Int := if i.val % 2 = 0 then 1 else 4

def rawU4 : Mat 4 1 := fun i _ => if i = 0 then 4 else if i = 1 then 1 else 0

def maskedS4 := matMul (diagMask firstMask4) colE0MinusE1

def whiteU4 := matMul (diagVec gains4) rawU4

def whiteS4 := matMul (diagVec gains4) maskedS4

theorem sigma4_positive : ∀ i, 0 < sigma4 i := by
  intro i
  unfold sigma4
  by_cases h : i.val % 2 = 0 <;> simp [h]

theorem white4_whitened_covariance :
    matMul (diagVec gains4)
      (matMul (diagVec sigma4) (matT (diagVec gains4)))=scaleI 16 := by
  rw [diagVec_covariance_sandwich]
  apply funext; intro i
  apply funext; intro j
  unfold diagVec scaleI gains4 sigma4
  by_cases hij:i=j
  · subst hij
    by_cases hi:i.val%2=0 <;> simp [hi]
  · simp [hij]

theorem white4_pr_ratio_four :
    0 < prDen (fun _ : Fin 4 => 16) ∧
      prNum (fun _ : Fin 4 => 16) = (4 : Int) * prDen (fun _ : Fin 4 => 16) :=
  constant_positive_pr_ratio_well_defined (by decide) 16 (by decide)

theorem rawU4_gram : matMul (matT rawU4) rawU4=scaleI 17 := by
  apply funext; intro i
  apply funext; intro j
  have hi:i=0 := fin1_eq_zero i
  have hj:j=0 := fin1_eq_zero j
  subst hi; subst hj
  rfl

theorem whiteU4_gram : matMul (matT whiteU4) whiteU4=scaleI 32 := by
  apply funext; intro i
  apply funext; intro j
  have hi:i=0 := fin1_eq_zero i
  have hj:j=0 := fin1_eq_zero j
  subst hi; subst hj
  rfl

theorem white4_stale_raw_projector_leak_nonzero :
    matMul (matT whiteU4) (matMul (pNull rawU4 17) whiteS4) ≠ matZero 1 1 := by
  intro h
  have h00 := congrFun (congrFun h 0) 0
  change (-12 : Int) = 0 at h00
  omega

theorem white4_repaired_projector_leak_zero :
    matMul (matT whiteU4) (matMul (pNull whiteU4 32) whiteS4) = matZero 1 1 :=
  uT_mul_pNull_update whiteU4 32 whiteU4_gram whiteS4

theorem white4_repaired_projector_energy_positive :
    0 < frobSq (matMul (pNull whiteU4 32) whiteS4) := by
  decide

theorem whitened_braid_null_annihilates {d k} (w:Mat d d) (u:Mat d k) (s:Int)
    (m:Fin d→Fin d→Bool) (upd:Mat d d)
    (hgram : matMul (matT (matMul w u)) (matMul w u)=scaleI s) :
    matMul (matMul (matT u) (matT w))
      (matMul (pNull (matMul w u) s) (matMul w (hadamardMask m upd)))=matZero k d := by
  have ht : matMul (matT u) (matT w)=matT (matMul w u) := (matT_matMul w u).symm
  rw [ht]
  exact uT_mul_pNull_update (matMul w u) s hgram (matMul w (hadamardMask m upd))
def collapsedDiag8 : Fin 8→Int := fun i=>if i.val<3 then 16 else 0

theorem collapsed_pr_factor :
    prNum collapsedDiag8=3*prDen collapsedDiag8 := by
  decide

theorem collapsed_pr_lt_six :
    prNum collapsedDiag8<6*prDen collapsedDiag8 := by
  decide

def pdDiag8 : Fin 8→Int := fun i=>if i.val<3 then 16 else 1

def pdWhiteDiag8 : Fin 8→Int := fun i=>if i.val<3 then 1 else 4

theorem pd_initial_pr_lt_six :
    prNum pdDiag8<6*prDen pdDiag8 := by
  decide

theorem pd_whitened_covariance :
    matMul (diagVec pdWhiteDiag8)
      (matMul (diagVec pdDiag8) (matT (diagVec pdWhiteDiag8)))=scaleI 16 := by
  rw [diagVec_covariance_sandwich]
  apply funext; intro i
  apply funext; intro j
  unfold diagVec scaleI pdWhiteDiag8 pdDiag8
  by_cases hij:i=j
  · subst hij
    by_cases hi:i.val<3 <;> simp [hi]
  · simp [hij]

theorem pd_whitened_pr_eight :
    prNum (fun _:Fin 8=>16)=8*prDen (fun _:Fin 8=>16) := by
  decide
theorem diag_sandwich_basis_eigenvalue {n} (w sigma:Fin n→Int) (i:Fin n) :
    (matMul (diagVec w) (matMul (diagVec sigma) (matT (diagVec w)))) i i =
      w i*sigma i*w i := by
  rw [diagVec_covariance_sandwich]
  simp [diagVec]

theorem diag_sandwich_no_offdiag_crosstalk {n} (w sigma:Fin n→Int) (i j:Fin n)
    (hij:i≠j) :
    (matMul (diagVec w) (matMul (diagVec sigma) (matT (diagVec w)))) i j=0 := by
  rw [diagVec_covariance_sandwich]
  unfold diagVec
  simp [hij]
def anyFin {n} (f:Fin n→Bool):Bool := Fin.foldr n (fun i acc => f i || acc) false

theorem anyFin_succ {n} (f:Fin (n+1)→Bool) : anyFin f = (f 0 || anyFin (fun i=>f i.succ)) := by
  unfold anyFin
  rw [Fin.foldr_succ]

theorem anyFin_eq_true_of_exists {n} (f:Fin n→Bool) (x:Fin n) (h:f x=true) : anyFin f=true := by
  induction n with
  | zero => exact Fin.elim0 x
  | succ n ih =>
      rw [anyFin_succ]
      cases x using Fin.cases with
      | zero => simp [h]
      | succ x0 =>
          have ht:=ih (fun i=>f i.succ) x0 h
          simp [ht]

def rowMaskOfElementMask {r c} (m:Fin r→Fin c→Bool) : Fin r→Bool :=
  fun i=>anyFin (fun j=>m i j)

def colMaskOfElementMask {r c} (m:Fin r→Fin c→Bool) : Fin c→Bool :=
  fun j=>anyFin (fun i=>m i j)

theorem rowMaskOfElementMask_covers {r c} (m:Fin r→Fin c→Bool) {i:Fin r} {j:Fin c}
    (h:m i j=true) : rowMaskOfElementMask m i=true :=
  anyFin_eq_true_of_exists _ j h

theorem colMaskOfElementMask_covers {r c} (m:Fin r→Fin c→Bool) {i:Fin r} {j:Fin c}
    (h:m i j=true) : colMaskOfElementMask m j=true :=
  anyFin_eq_true_of_exists _ i h

theorem element_mask_left_row_repair {r c} (m:Fin r→Fin c→Bool) (x:Mat r c) :
    matMul (diagMask (rowMaskOfElementMask m)) (hadamardMask m x)=hadamardMask m x := by
  rw [diagMask_mul]
  apply funext; intro i; apply funext; intro j
  unfold hadamardMask
  by_cases hm:m i j=true
  · have hr:=rowMaskOfElementMask_covers m hm
    simp [hm,hr]
  · simp [hm]

theorem element_mask_right_col_repair {r c} (m:Fin r→Fin c→Bool) (x:Mat r c) :
    matMul (hadamardMask m x) (diagMask (colMaskOfElementMask m))=hadamardMask m x := by
  rw [mul_diagMask]
  apply funext; intro i; apply funext; intro j
  unfold hadamardMask
  by_cases hm:m i j=true
  · have hc:=colMaskOfElementMask_covers m hm
    simp [hm,hc]
  · simp [hm]

theorem row_mask_repair_left_right_no_leak {d k p} (u:Mat d k) (s:Int)
    (hg : matMul (matT u) u = scaleI s) (mask:Fin d→Bool)
    (hcomm:matMul (diagMask mask) (pAllow u)=matMul (pAllow u) (diagMask mask))
    (upd:Mat d p) :
    matMul (matT u)
      (matMul (diagMask mask)
        (matMul (pNull u s) (matMul (diagMask mask) upd)))=matZero k p :=
  leakage_zero_of_diagMask_commutes u s hg mask hcomm (matMul (diagMask mask) upd)
end OrthGateWhiteCert
