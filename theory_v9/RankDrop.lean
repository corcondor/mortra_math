import Std
set_option autoImplicit false
set_option maxHeartbeats 0
namespace MortraRankDrop

def x (a b : Bool) : Bool := Bool.xor a b
def m (a b : Bool) : Bool := a && b

-- Pointwise over GF(2): a shared product z is extracted into the XOR of masks.
theorem collectTwo (a b u v z : Bool) :
    x (x (m a (x u z)) (m b (x v z))) (m (x a b) z) =
      x (m a u) (m b v) := by
  cases a <;> cases b <;> cases u <;> cases v <;> cases z <;> decide

def old : List (Bool × Bool) → Bool
  | [] => false
  | (a,b)::xs => x (m a b) (old xs)
def modified (z : Bool) : List (Bool × Bool) → Bool
  | [] => false
  | (a,b)::xs => x (m a (x b z)) (modified z xs)
def sumFactors : List (Bool × Bool) → Bool
  | [] => false
  | (a,_)::xs => x a (sumFactors xs)

theorem collectStep (a b z u v : Bool) :
    x (x (m a (x b z)) u) (m (x a v) z) =
      x (m a b) (x u (m v z)) := by
  cases a <;> cases b <;> cases z <;> cases u <;> cases v <;> decide

-- Arbitrary number of slices, no dimensions or matrix entries assumed.
theorem collect (z : Bool) (rows : List (Bool × Bool)) :
    x (modified z rows) (m (sumFactors rows) z) = old rows := by
  induction rows with
  | nil => cases z <;> decide
  | cons head tail ih =>
    rcases head with ⟨a,b⟩
    change x (x (m a (x b z)) (modified z tail))
        (m (x a (sumFactors tail)) z) = x (m a b) (old tail)
    rw [collectStep, ih]

-- Kernel characterization of the rank-one perturbation I+u*ell.
-- A zero image implies v_i = u_i * ell(v) pointwise.
theorem kernelCoordinate (v u e : Bool) (h : x v (m u e) = false) :
    v = m u e := by
  cases v <;> cases u <;> cases e <;> simp_all [x,m]

theorem kernelSpan {ι : Type} (u v : ι → Bool) (ell : (ι → Bool) → Bool)
    (h : ∀ i : ι, x (v i) (m (u i) (ell v)) = false) :
    v = (fun _ : ι => false) ∨ v = u := by
  cases he : ell v with
  | false =>
    left
    funext i
    have h' := kernelCoordinate (v i) (u i) (ell v) (h i)
    rw [he] at h'
    cases hu : u i <;> simp_all [m]
  | true =>
    right
    funext i
    have h' := kernelCoordinate (v i) (u i) (ell v) (h i)
    rw [he] at h'
    cases hu : u i <;> simp_all [m]

theorem witnessInKernel {ι : Type} (u : ι → Bool) (ell : (ι → Bool) → Bool)
    (h : ell u = true) : ∀ i : ι, x (u i) (m (u i) (ell u)) = false := by
  intro i
  rw [h]
  cases hu : u i <;> decide

#print axioms collect
#print axioms kernelSpan
#print axioms witnessInKernel
end MortraRankDrop
