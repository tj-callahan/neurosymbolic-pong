def clampPaddle (lo hi y : Int) : Int :=
  max lo (min hi y)

theorem paddle_stays_in_court (lo hi y : Int) (h : lo ≤ hi) :
    lo ≤ clampPaddle lo hi y ∧ clampPaddle lo hi y ≤ hi := by
  unfold clampPaddle
  omega