# Minsky (`.msk`) Syntax & Error Troubleshooting Cheatsheet

## 1. Top-Level Forms

### Standalone Module (`defmodule`)
```lisp
(defmodule MyCircuit
  (:target qwen3-dense
    :vocab-size 64
    :d-model 256
    :num-layers 4
    :num-heads 8        ; must be divisible by :num-kv-heads
    :num-kv-heads 2
    :head-dim 64        ; must be even >= 16
    :intermediate-size 512
    :rope-theta 10000.0 ; optional (default 10000.0 standalone, 1000000.0 graft)
    :max-context 2048)) ; optional (default 2048)
```

### Pretrained Host Graft (`defgraft`)
```lisp
(include "../std/ffi.msk") ; resolved portably even outside repo tree

(defgraft MyGraft
  (:host "Qwen/Qwen3-4B"
   :host-layers (18 20 31 32 33 34 35) ; strictly ascending host layer indices
   :mode (:extend-width 184)           ; default (:extend-width :auto); or (:schur-inplace :auto) [\Delta Params == 0]; or (:overlay-scope :null-dim 160)
   :max-context 2048))

(defprobes "data/my_probes.json")
```

---

## 2. Geometric Charts & Schema

```lisp
(defsimplex  Role3     (Src Dst Idle))
(defpolytope Taxon4    (:dim 3) (Cat Tiger Dog Wolf)
  (:cluster 0.70 (Cat Tiger))
  (:cluster 0.70 (Dog Wolf)))
(defcycle    Weekday7  (:periods (7 7)) (Mon Tue Wed Thu Fri Sat Sun))
(defscalar   TempSc    (:lo -10.0 :hi 40.0))
(defenum     EntityId  (:max-entries 256 :min-margin 0.35) (E0 E1 E2))
(defsymbol   VarSym    (:dim 10))

(defatlas ExtAtlas "data/pinned.safetensors")

(defschema
  (req tokRole  Role3    :gain 1.2)
  (opt varName  VarSym   :gain 1.2)
  (opt wkDay    Weekday7 :gain 1.4 :in-span (:atlas ExtAtlas "L0.weekday_span"))
  (opt depTemp  TempSc   :gain 1.5 :when (pole= tokRole Src)))
```

---

## 3. Associative Lookup Tables (`deftable` / `deftable-file`)

- Keys: single chart `:key ChartA` or tuple `:key (ChartA ChartB ...)` (`Simplex`, `Polytope`, `Cycle`, or `EnumJL` — **never** `Scalar` or `Symbol`). Wildcard `_` matches any pole.
- Values: discrete chart (`Simplex`, `Polytope`, `Cycle`, `EnumJL`) — **never** `Symbol`.
- Optional `:max-error 0.001` controls SwiGLU gate leakage tolerance.

```lisp
(deftable CarryAdder (:key (Digit10 Digit10 CarryBit) :val Digit10 :max-error 0.0015)
  ((D0 D0 Carry0) D0)
  ((D0 D0 Carry1) D1))

(deftable-file FullMod10 (:key (Digit10 Digit10) :val Digit10) "data/mod10.json")
```

---

## 4. Attention Sub-Layer (`:attn`)

```lisp
(:attn
  (init fetchedVal
    (attend
      :match   (and (pole= tokRole Src) (sym= queryVar bindVar))
      :where   (nearest :slope 0.5) ; global | (at-offset 2) | (window 1 6) | (nearest-excl-self :max-d 8) | (nearest :slope s)
      :extract (slot srcVal)        ; or (const-pole Role3 Dst)
      :sharp   14.0))
  (init-when (just? queryTrigger) optOut
    (attend :match (just? targetSlot) :where global :extract (slot targetSlot))))
```
- **Constraint**: Number of parallel `attend` statements in one layer must be `<= :num-kv-heads` (standalone). In `OverlayScope` graft mode, `:match any-token` is rejected (must filter keys so background tokens park cleanly on the `t = 0` sink).

---

## 5. MLP Sub-Layer (`:mlp`)

```lisp
(:mlp
  ;; Write forms: init | init-when | replace | replace-when
  (init      slotA (const-pole Role3 Src))
  (init-when (pole= tokRole Src) depTemp (const-scalar TempSc 12.5))
  (replace-when (just? depTemp) depTemp (slide depTemp :scale 1.5 :shift -2.0))
  (replace-when (pole= tokRole Src) depTemp
    (spline depTemp ((-10.0 0.0) (0.0 0.0) (40.0 40.0)) :max-error 0.02))
  (init nextDay (rotate wkDay +3))
  (init mapped  (map-poles tokRole ((Src Dst) (Dst Src))))
  (init looked  (lookup CarryAdder (dA dB cIn)))

  ;; Disjoint multi-branch match
  (match
    ((and (pole= tokRole Src) (just? slotA))    (init outSlot (copy slotA)))
    ((and (pole= tokRole Src) (nothing? slotA)) (init outSlot (const-pole Role3 Idle))))

  ;; Reclaim optional slot subspace columns
  (clear slotA nextDay))
```

---

## 6. Host-Guest FFI Forms (`defgraft` Only)

```lisp
(at-host-layer 6
  (enrich-lex "country_donor" (("Virelia" "Estonia") ("Korvath" "Japan")))
  (enrich-lex "gender_trait"  (("Zorvan Kael" "Male") ("Mirela Vost" "Female"))
    :contrast-poles ("Male" "Female") :scale 2.35))

(at-host-layer 16
  (read-local-chart personLex Person8 "ffi_person_lex") ; omits :lambda -> automatic closed-form GCV!
  (read-local-chart cursor    Step4   "ffi_cursor"
    :lock-any (ffiPerson argSrc) :emits-clock t))

;; Sequential `(layer 0 ...)` OR explicit host-indexed `(at-layer 18 ...)`
(at-layer 35
  (:attn)
  (:mlp (init outDigit (copy finalOnes)))
  (:export-host (:to-answer-fiber (:tokens ("0" "1" "2" "3" "4" "5" "6" "7" "8" "9")) :scale 44.0) outDigit))
```

---

## 7. Compiler Diagnostic Quick-Fix Table

| Error Name | Cause | Fix |
| :--- | :--- | :--- |
| `NonPSDPolytopeError` | `:cluster` correlations violate positive semi-definiteness | Relax negative/conflicting `:cluster` cosines so the Gram matrix eigenvalues are `>= 0`. |
| `PolytopeRankCollapseError` | `:dim` is smaller than required metric rank or two poles have `cos >= 0.98` | Increase `:dim` on `(defpolytope Name (:dim D) ...)`. |
| `CyclePeriodAliasingError` | All `:periods` divide a pole offset `< K`, colliding distinct poles at `cos = 1.0` | Use a period `>= K` (e.g. `(:periods (7 7))` for 7 poles). |
| `ReynoldsParametricityError` | `defsymbol` used in `deftable`, `defunembed`, or non-unification MLP op | Use `defsimplex` / `defenum` for static table keys/values; keep `defsymbol` strictly for `(sym= q k)` and `copy`. |
| `GuardContextError` | `(sym= ...)` or `(chart= ...)` placed in an `:mlp` guard | Move bilinear unification into `(:attn (attend :match (sym= a b) ...))` and latch a discrete flag/value slot. |
| `UninitializedSlotReadError` | Reading an `opt` slot before `init`, after `clear`, or in the **same** `:mlp` that initialized it | Initialize in an earlier layer (or in `:attn` of the same layer), and do not read after `clear`. |
| `SlotTypestateError` | Calling `init` on an already-live slot, `replace` on an uninitialized `opt` slot, or `defunembed` on a cleared/unwritten slot | Use `replace` / `replace-when` to mutate a live slot, and keep output slots live through the final layer. |
| `OverlappingTableRowsError` | Two active `deftable` rows match a common key tuple (e.g. `(A _)` and `(_ B)`) | Make row patterns mutually exclusive (parallel SwiGLU neurons sum rather than short-circuit!). |
| `NonDisjointMatchArmsError` | Two `match` arms writing the same slot can fire simultaneously | Conjoin `(nothing? otherSlot)` or distinct poles so guards are provably disjoint. |
| `DependentFiberReadError` | Accessing a `:when (pole= p Pole)` slot without `(pole= p Pole)` in the enclosing guard | Add `(pole= p Pole)` to the `init-when` / `replace-when` / `match` guard. |
| `DependentFiberInvalidationError` | Mutating or clearing `parent` while a dependent child fiber slot is still live | `(clear childSlot)` in an earlier layer before mutating `parent`. |
| `SplineContractViolation` | Requested `:max-error` on `(spline ...)` is below SwiGLU soft-corner + BF16 precision floor | Relax `:max-error` (typically `>= 0.015` on `[-4, 4]`) or split wide knots. |
| `HeadEnergyBudgetExceeded` | Requested `:sharp` / Fourier window exceeds Cauchy-Schwarz QK-RMSNorm energy on that host layer | Lower `:sharp` (e.g. `12.0–14.0`) or move `(:attn ...)` to a layer with healthy short-wavelength `q_norm * k_norm` (check via `minskyc inspect-sinks`). |
| `MissingAttentionSinkError` | `(attend ...)` used on a host layer lacking both a `t = 0` massive sink and a separable `<bos>`/`pos==0` token | Ensure inputs begin with a consistent BOS/prefix token on pre-sink layers or place `(:attn ...)` after the host's sink emergence layer (`L06+` on `Qwen3-4B`). |
| `CausalPrefixLabelConflictError` | Two `probes.json` records share an identical BPE prefix `ids[0..=t]` with conflicting probe labels (`PoleA` vs unlabeled `OUT`) | Label the shared prefix consistently across all `neg_weight > 0` records, or set `"neg_weight": 0.0` on donor-only records. |
| `InPlaceMlpCapacityExceeded` / `InPlaceAttentionCapacityExceeded` | `(:schur-inplace ...)` layer requires `> 50%` of host `intermediate_size` or `> 50%` of host KV-groups after GQA sub-head packing | Split `:mlp` tables (`lookup-shard`) or parallel `:attn` ops across adjacent host layers, or use `(:extend-width :auto)`. |
| `XrayBackgroundInterferenceError` | Fixed-width graft mode perturbed `> 2.5%` of background tokens | Switch to `(:schur-inplace :auto)` (for `\Delta Params == 0` with G-Schur isolation) or default `(:extend-width :auto)`, or tighten `:lock-on` guards. |
