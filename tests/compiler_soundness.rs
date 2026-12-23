//! Comprehensive Soundness, Negative-UI, BF16 Round-Trip, & Synthetic Host-Graft Test Suite (`tests/compiler_soundness.rs`).
//!
//! Verifies:
//!   1. Zero panics across malformed S-expressions and truncated/invalid Minsky forms.
//!   2. Portable embedded `@std/ffi.msk` resolution from outside the repository tree.
//!   3. All static geometric, parametricity, typestate, parallel-sublayer hazard, disjointness,
//!      dependent-fiber, and BF16 spline-error contracts.
//!   4. End-to-end BF16 `.safetensors` synthesis & reload accuracy on `BioYearPureAttn` (`14/14`),
//!      `GeometricPrimitivesLab` (`12/12`), and a Zero-On Guarded `SplineScalar` + `Replace` + `Clear` isolation test.
//!   5. End-to-end synthetic `Qwen3` surgical `defgraft` (`ExtendWidth`, automatic GCV `:lambda`,
//!      `replace`, `clear`, BF16-in-the-loop quantization, uniform HF tensor shapes, and `KL == 0.0`).

use minsky::{
    codebook, compile_check_file, compile_check_str, cuda_backend::ComputeDevice, eval, graft,
    linalg, qwen3::Qwen3Model, safetensors_io, sexpr, synth,
};
use serde_json::json;
use std::path::{Path, PathBuf};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn make_temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "minsky_v04_test_{}_{}",
        tag,
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn test_malformed_inputs_never_panic_and_render_snippets() {
    let tmp = make_temp_dir("malformed");
    let bad_inputs = [
        "(",
        "[)",
        "\"unterminated",
        "(:",
        "(defmodule)",
        "(defmodule M (:target unknown-arch :vocab-size 8 :d-model 16 :num-layers 1 :num-heads 2 :num-kv-heads 1 :head-dim 16 :intermediate-size 32))",
        "(defmodule M (:vocab-size 8 :d-model 16 :num-layers 1 :num-heads 2 :num-kv-heads 1 :head-dim 15 :intermediate-size 32))",
        "(defgraft)",
        "(defgraft G (:host-layers (4 2)))",
        "(defsimplex)",
        "(defsimplex S (OnlyOne))",
        "(defpolytope P (:dim 2))",
        "(defcycle C (:periods ()) (A B))",
        "(defscalar Sc (:lo 5.0 :hi 2.0))",
        "(defenum E (:max-entries 2) (A B C))",
        "(defsymbol Sym (:dim 1))",
        "(defmodule M (:vocab-size 8 :d-model 16 :num-layers 1 :num-heads 2 :num-kv-heads 1 :head-dim 16 :intermediate-size 32))\n(defsimplex S (A B))\n(defschema (req x S :unknown-opt 1))",
        "(defmodule M (:vocab-size 8 :d-model 16 :num-layers 1 :num-heads 2 :num-kv-heads 1 :head-dim 16 :intermediate-size 32))\n(defsimplex S (A B))\n(defschema (req x S))\n(defvocab (:bos \"<b>\" :default ((x A))) (\"a\" ((x A))))\n(defunembed (:slot x ((A \"a\"))))\n(layer -1 (:attn) (:mlp))",
        "(defmodule M (:vocab-size 8 :d-model 16 :num-layers 1 :num-heads 2 :num-kv-heads 1 :head-dim 16 :intermediate-size 32))\n(defsimplex S (A B))\n(defschema (opt x S))\n(defvocab (:bos \"<b>\" :default ()) (\"a\" ((x A))))\n(defunembed (:slot x ((A \"a\"))))\n(layer 0 (:attn (init)) (:mlp))",
        "(defmodule M (:vocab-size 8 :d-model 16 :num-layers 1 :num-heads 2 :num-kv-heads 1 :head-dim 16 :intermediate-size 32))\n(defsimplex S (A B))\n(defschema (opt x S))\n(defvocab (:bos \"<b>\" :default ()) (\"a\" ((x A))))\n(defunembed (:slot x ((A \"a\"))))\n(layer 0 (:attn) (:mlp (init x (map-poles))))",
        "(defmodule M (:vocab-size 8 :d-model 16 :num-layers 1 :num-heads 2 :num-kv-heads 1 :head-dim 16 :intermediate-size 32))\n(defsimplex S (A B))\n(defschema (opt x S))\n(defvocab (:bos \"<b>\" :default ()) (\"a\" ((x A))))\n(defunembed (:slot x ((A \"a\"))))\n(layer 0 (:attn) (:mlp (init x (lookup-shard))))",
    ];

    for (idx, src) in bad_inputs.iter().enumerate() {
        let fpath = tmp.join(format!("bad_{}.msk", idx));
        std::fs::write(&fpath, src).unwrap();
        let res = compile_check_file(&fpath);
        assert!(res.is_err(), "expected error on bad input #{}: {}", idx, src);
        let msg = format!("{:#}", res.unwrap_err());
        let rendered = sexpr::format_diagnostic_with_snippet(&msg, None);
        assert!(!rendered.is_empty());
    }
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn test_embedded_std_ffi_portable_resolution_and_keyword_protection() {
    let tmp = make_temp_dir("portable_std");
    // Notice `tmp` has NO `../std/ffi.msk` on disk — must resolve from `EMBEDDED_STD_FFI_MSK`!
    let probes_p = tmp.join("p.json");
    std::fs::write(
        &probes_p,
        serde_json::to_string(&json!({
            "records": [
                {
                    "text": "alpha beta",
                    "span_labels": [
                        { "probe": "p_role", "span": "alpha", "pole": "R0" },
                        { "probe": "p_val", "span": "alpha", "pole": "V0" }
                    ]
                }
            ]
        }))
        .unwrap(),
    )
    .unwrap();

    let src = r#"
      (include "../std/ffi.msk")
      (defgraft PortableTest (:host "Qwen/Qwen3-4B" :host-layers (18)))
      (defprobes "p.json")
      (defsimplex Role2 (R0 R1))
      (defsimplex Val2  (V0 V1))
      (defschema (opt outV Val2))
      (at-host-layer 16
        (read-local-chart rSlot Role2 "p_role")
        (read-local-chart vSlot Val2  "p_val"))
      (layer 0
        (:attn (deref-core-role rSlot R0 vSlot outV))
        (:mlp))
    "#;
    let prog = compile_check_str("portable.msk", src, &tmp).expect("embedded std/ffi.msk should check");
    assert_eq!(prog.layers.len(), 1);
    assert_eq!(prog.layers[0].attn.len(), 1);

    // `defcircuit` parameter shadowing reserved keyword `init` must be rejected!
    let shadow_src = r#"
      (defcircuit bad-circ (init out)
        (:attn)
        (:mlp (init out (const-pole Role2 R0))))
    "#;
    let err = compile_check_str("shadow.msk", shadow_src, &tmp).unwrap_err();
    assert!(format!("{:#}", err).contains("reserved Minsky keyword"));

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn test_typechecker_static_soundness_matrix() {
    let tmp = make_temp_dir("soundness");
    let hdr = r#"
      (defmodule T (:target qwen3-dense :vocab-size 16 :d-model 64 :num-layers 2 :num-heads 4 :num-kv-heads 2 :head-dim 32 :intermediate-size 256))
    "#;

    let cases: &[(&str, &str)] = &[
        // 1. Non-PSD Polytope
        (
            "NonPSDPolytopeError",
            r#"
            (defpolytope BadP (:dim 2) (A B C)
              (:cluster 0.90 (A B)) (:cluster 0.90 (B C)) (:cluster -0.95 (A C)))
            "#,
        ),
        // 2. Rank-collapsed Polytope
        (
            "PolytopeRankCollapseError",
            r#"
            (defpolytope CollP (:dim 1) (A B C D))
            "#,
        ),
        // 3. Cycle period aliasing (`T=3` with `6` poles -> pole 0 and pole 3 collide at cos=1.0!)
        (
            "CyclePeriodAliasingError",
            r#"
            (defcycle BadCyc (:periods (3)) (P0 P1 P2 P3 P4 P5))
            "#,
        ),
        // 4. Reynolds Parametricity: `defsymbol` in `deftable` `:val`
        (
            "ReynoldsParametricityError",
            r#"
            (defsimplex K2 (K0 K1))
            (defsymbol Sym (:dim 8))
            (deftable BadTbl (:key K2 :val Sym) (K0 Any))
            "#,
        ),
        // 5. `defscalar` in `deftable` `:key`
        (
            "defscalar",
            r#"
            (defscalar Sc (:lo 0.0 :hi 1.0))
            (defsimplex V2 (V0 V1))
            (deftable BadScTbl (:key Sc :val V2) (V0 V0))
            "#,
        ),
        // 6. `sym=` inside `:mlp` guard
        (
            "GuardContextError",
            r#"
            (defsimplex S2 (A B))
            (defsymbol Sym (:dim 8))
            (defschema (req tag S2) (opt s1 Sym) (opt s2 Sym) (opt out S2))
            (defvocab (:bos "<b>" :default ((tag A))) ("a" ((s1 (@sym "x")) (s2 (@sym "x")))))
            (defunembed (:slot out ((A "a"))))
            (layer 0 (:attn) (:mlp (init-when (sym= s1 s2) out (const-pole S2 A))))
            (layer 1 (:attn) (:mlp))
            "#,
        ),
        // 7. `(just? reqSlot)` on `req` slot
        (
            "applied to `req` slot",
            r#"
            (defsimplex S2 (A B))
            (defschema (req tag S2) (opt out S2))
            (defvocab (:bos "<b>" :default ((tag A))) ("a" ((tag B))))
            (defunembed (:slot out ((A "a"))))
            (layer 0 (:attn) (:mlp (init-when (just? tag) out (const-pole S2 A))))
            (layer 1 (:attn) (:mlp))
            "#,
        ),
        // 8. Reading uninitialized `opt` slot
        (
            "UninitializedSlotReadError",
            r#"
            (defsimplex S2 (A B))
            (defschema (req tag S2) (opt ghost S2) (opt out S2))
            (defvocab (:bos "<b>" :default ((tag A))) ("a" ((tag B))))
            (defunembed (:slot out ((A "a"))))
            (layer 0 (:attn) (:mlp (init-when (just? ghost) out (copy ghost))))
            (layer 1 (:attn) (:mlp))
            "#,
        ),
        // 9a. Use-after-`clear` (reading `tmp` in `:mlp` after `clear` in prior layer)
        (
            "UninitializedSlotReadError",
            r#"
            (defsimplex S2 (A B))
            (defschema (req tag S2) (opt tmp S2) (opt out S2))
            (defvocab (:bos "<b>" :default ((tag A) (tmp A))) ("a" ((tag B) (tmp B))))
            (defunembed (:slot out ((A "a"))))
            (layer 0 (:attn) (:mlp (clear tmp)))
            (layer 1 (:attn) (:mlp (init out (copy tmp))))
            "#,
        ),
        // 9b. `defunembed` reading a slot cleared before final layer
        (
            "SlotTypestateError",
            r#"
            (defsimplex S2 (A B))
            (defschema (req tag S2) (opt tmp S2))
            (defvocab (:bos "<b>" :default ((tag A))) ("a" ((tag B))))
            (defunembed (:slot tmp ((A "a"))))
            (layer 0 (:attn) (:mlp (init tmp (const-pole S2 A))))
            (layer 1 (:attn) (:mlp (clear tmp)))
            "#,
        ),
        // 10. Intra-`:mlp` write + read parallel hazard
        (
            "UninitializedSlotReadError",
            r#"
            (defsimplex S2 (A B))
            (defschema (req tag S2) (opt mid S2) (opt out S2))
            (defvocab (:bos "<b>" :default ((tag A))) ("a" ((tag B))))
            (defunembed (:slot out ((A "a"))))
            (layer 0 (:attn) (:mlp
              (init mid (const-pole S2 A))
              (init out (copy mid))))
            (layer 1 (:attn) (:mlp))
            "#,
        ),
        // 11. Double-`init` on already-live slot
        (
            "SlotTypestateError",
            r#"
            (defsimplex S2 (A B))
            (defschema (req tag S2) (opt out S2))
            (defvocab (:bos "<b>" :default ((tag A))) ("a" ((tag B))))
            (defunembed (:slot out ((A "a"))))
            (layer 0 (:attn) (:mlp (init out (const-pole S2 A))))
            (layer 1 (:attn) (:mlp (init out (const-pole S2 B))))
            "#,
        ),
        // 12. Overlapping `deftable` rows
        (
            "OverlappingTableRowsError",
            r#"
            (defsimplex S2 (A B))
            (deftable BadOverlap (:key (S2 S2) :val S2)
              ((A _) A)
              ((_ B) B))
            "#,
        ),
        // 13. Overlapping `match` arms writing same destination slot
        (
            "NonDisjointMatchArmsError",
            r#"
            (defsimplex S2 (A B))
            (defschema (req tag S2) (opt flag S2) (opt out S2))
            (defvocab (:bos "<b>" :default ((tag A))) ("a" ((tag A) (flag B))))
            (defunembed (:slot out ((A "a"))))
            (layer 0 (:attn) (:mlp
              (match
                ((pole= tag A) (init out (const-pole S2 A)))
                ((and (pole= tag A) (just? flag)) (init out (const-pole S2 B))))))
            (layer 1 (:attn) (:mlp))
            "#,
        ),
        // 14. Unguarded Dependent-Fiber Read
        (
            "DependentFiberReadError",
            r#"
            (defsimplex Dom2 (D0 D1))
            (defsimplex Val2 (V0 V1))
            (defschema
              (req dom Dom2)
              (opt depV Val2 :when (pole= dom D0))
              (opt outV Val2))
            (defvocab (:bos "<b>" :default ((dom D0))) ("a" ((dom D0))))
            (defunembed (:slot outV ((V0 "a"))))
            (layer 0 (:attn) (:mlp (init-when (pole= dom D0) depV (const-pole Val2 V0))))
            (layer 1 (:attn) (:mlp (init outV (copy depV))))
            "#,
        ),
        // 15. Mutating parent slot while dependent child fiber is live
        (
            "DependentFiberInvalidationError",
            r#"
            (defsimplex Dom2 (D0 D1))
            (defsimplex Val2 (V0 V1))
            (defschema
              (req dom Dom2)
              (opt depV Val2 :when (pole= dom D0)))
            (defvocab (:bos "<b>" :default ((dom D0))) ("a" ((dom D0))))
            (defunembed (:slot dom ((D0 "a"))))
            (layer 0 (:attn) (:mlp (init-when (pole= dom D0) depV (const-pole Val2 V0))))
            (layer 1 (:attn) (:mlp (replace dom (const-pole Dom2 D1))))
            "#,
        ),
        // 16. Unsatisfiable BF16 SwiGLU spline `:max-error 0.0001`
        (
            "SplineContractViolation",
            r#"
            (defsimplex S2 (A B))
            (defscalar Sc (:lo -2.0 :hi 2.0))
            (defschema (req tag S2) (req x Sc) (opt y Sc))
            (defvocab (:bos "<b>" :default ((tag A) (x 0.0))) ("a" ((x 1.0))))
            (defunembed (:slot y ((0.0 "a") (1.0 "a"))))
            (layer 0 (:attn) (:mlp
              (init y (spline x ((-2.0 0.0) (0.0 0.0) (2.0 2.0)) :max-error 0.0001))))
            (layer 1 (:attn) (:mlp))
            "#,
        ),
    ];

    for (expected_substr, body) in cases {
        let full = format!("{}\n{}", hdr, body);
        let err = compile_check_str("case.msk", &full, &tmp)
            .expect_err(&format!("expected failure containing '{}'", expected_substr));
        let msg = format!("{:#}", err);
        assert!(
            msg.contains(expected_substr),
            "expected '{}' in error, got:\n{}",
            expected_substr,
            msg
        );
    }

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn test_standalone_examples_and_guarded_spline_isolation_bf16_roundtrip() {
    let root = repo_root();
    let tmp = make_temp_dir("standalone_e2e");

    // 1. `BioYearPureAttn` (`examples/bio_year_standalone.msk`) -> 14/14 on BF16 reload!
    let bio_prog =
        compile_check_file(&root.join("examples/bio_year_standalone.msk")).expect("check bio_year");
    let bio_ckpt = tmp.join("bio_ckpt");
    synth::synthesize_standalone(&bio_prog, &bio_ckpt).expect("synth bio_year");
    let bio_res = eval::verify_standalone_checkpoint(
        &bio_ckpt,
        &root.join("examples/tests/bio_year_standalone.json"),
        true,
    )
    .expect("verify bio_year");
    assert_eq!(bio_res["passed"], 14);
    assert_eq!(bio_res["total"], 14);

    // 2. `GeometricPrimitivesLab` (`examples/geometric_primitives.msk`) -> 12/12 on BF16 reload!
    //    Also verify multi-harmonic `Weekday7 (:periods (7 7))` achieved low rival cosine (`< 0.25`)!
    let atlas_path = root.join("examples/data/pinned_weekday_atlas.safetensors");
    if !atlas_path.exists() {
        let mut rng = codebook::Sha256Rng::new("minsky::init_atlas");
        let mut mat = vec![0.0f32; 128 * 5];
        for v in &mut mat {
            *v = rng.next_normal() as f32;
        }
        let q = linalg::qr_orthonormalize(&mat, 128, 5).unwrap();
        safetensors_io::write_safetensors_bf16(
            &atlas_path,
            &[("L0.weekday_span".to_string(), vec![128, 5], q)],
        )
        .unwrap();
    }
    let geom_prog = compile_check_file(&root.join("examples/geometric_primitives.msk"))
        .expect("check geometric_primitives");
    let wk_chart = geom_prog
        .charts
        .iter()
        .find(|c| c.name == "Weekday7")
        .unwrap();
    assert!(
        wk_chart.worst_rival_cos < 0.25,
        "multi-harmonic (:periods (7 7)) should lower worst_rival_cos below 0.25, got {}",
        wk_chart.worst_rival_cos
    );
    let geom_ckpt = tmp.join("geom_ckpt");
    synth::synthesize_standalone(&geom_prog, &geom_ckpt).expect("synth geom_lab");
    let geom_res = eval::verify_standalone_checkpoint(
        &geom_ckpt,
        &root.join("examples/tests/geometric_primitives.json"),
        false,
    )
    .expect("verify geom_lab");
    assert_eq!(geom_res["passed"], 12);
    assert_eq!(geom_res["total"], 12);

    // 3. Zero-On Guarded `SplineScalar` + `Scalar` `CopySlot` + `Replace` Isolation Test:
    //    Token `"inactive_high"` has `x = 3.0` (`> knot 0.0`!) AND `mode = ModeIdle` (guard FALSE!),
    //    with `outY` pre-initialized to `0.0`: if spline hinge leaked when `mode == ModeIdle`,
    //    `outY` would become `3.0` (`"Y_3"`) instead of staying `0.0` (`"Y_0"`)!
    let spline_guard_src = r#"
      (defmodule GuardedSplineTest
        (:target qwen3-dense
          :vocab-size 16
          :d-model 64
          :num-layers 2
          :num-heads 2
          :num-kv-heads 1
          :head-dim 32
          :intermediate-size 128))

      (defsimplex Mode2 (ModeIdle ModeSpline))
      (defscalar  ValSc (:lo -2.0 :hi 4.0))

      (defschema
        (req mode Mode2 :gain 1.2)
        (req xIn  ValSc :gain 1.2)
        (opt xBuf ValSc :gain 1.2)
        (req outY ValSc :gain 1.6))

      (defvocab
        (:bos "<bos>" :default ((mode ModeIdle) (xIn 0.0) (outY 0.0)))
        ("idle_x3"   ((mode ModeIdle)   (xIn 3.0)  (outY 0.0)))
        ("active_x3" ((mode ModeSpline) (xIn 3.0)  (outY 0.0)))
        ("active_xm1"((mode ModeSpline) (xIn -1.0) (outY 0.0)))
        ("Y_0"       ((mode ModeIdle)   (xIn 0.0)  (outY 0.0)))
        ("Y_3"       ((mode ModeIdle)   (xIn 0.0)  (outY 0.0))))

      (defunembed
        (:slot outY :scale 24.0
         ((0.0 "Y_0") (3.0 "Y_3"))))

      (layer 0
        (:attn)
        (:mlp (init xBuf (copy xIn))))

      (layer 1
        (:attn)
        (:mlp
          (replace-when (pole= mode ModeSpline) outY
            (spline xBuf ((-2.0 0.0) (0.0 0.0) (4.0 4.0)) :max-error 0.02))))
    "#;
    let sp_prog = compile_check_str("spline_guard.msk", spline_guard_src, &tmp).unwrap();
    let sp_ckpt = tmp.join("sp_ckpt");
    synth::synthesize_standalone(&sp_prog, &sp_ckpt).unwrap();
    let sp_suite = tmp.join("sp_suite.json");
    std::fs::write(
        &sp_suite,
        serde_json::to_string(&json!({
            "name": "GuardedSplineSuite",
            "cases": [
                { "tokens": ["idle_x3"],    "expected": "Y_0" },
                { "tokens": ["active_x3"],  "expected": "Y_3" },
                { "tokens": ["active_xm1"], "expected": "Y_0" }
            ]
        }))
        .unwrap(),
    )
    .unwrap();
    let sp_res = eval::verify_standalone_checkpoint(&sp_ckpt, &sp_suite, false).unwrap();
    assert_eq!(sp_res["passed"], 3, "guarded spline failed: {}", sp_res);

    let _ = std::fs::remove_dir_all(&tmp);
}

/// Build a tiny self-contained synthetic pretrained `Qwen3` host directory (with minimal ByteLevel BPE
/// `vocab.json` + `merges.txt` + `config.json` + `model.safetensors`) to test `minskyc graft` end-to-end!
fn build_mini_synthetic_host(host_dir: &Path) {
    std::fs::create_dir_all(host_dir).unwrap();
    // Minimal byte-level BPE vocab mapping ASCII printable chars + merged words `"alpha"`, `"beta"`, `"ans0"`, `"ans1"`
    let mut vocab = serde_json::Map::new();
    let mut next_id = 0u32;
    for ch in '!'..='~' {
        vocab.insert(ch.to_string(), json!(next_id));
        next_id += 1;
    }
    // GPT-2 space byte `0x20` maps to `U+0120` (`'Ġ'`)
    vocab.insert("\u{0120}".to_string(), json!(next_id));
    next_id += 1;
    let merges = [
        ("a", "l", "al"),
        ("al", "p", "alp"),
        ("alp", "h", "alph"),
        ("alph", "a", "alpha"),
        ("b", "e", "be"),
        ("be", "t", "bet"),
        ("bet", "a", "beta"),
        ("\u{0120}", "0", "\u{0120}0"),
        ("\u{0120}", "1", "\u{0120}1"),
    ];
    let mut merges_txt = String::from("#version: 0.2\n");
    for (a, b, ab) in merges {
        merges_txt.push_str(&format!("{} {}\n", a, b));
        vocab.insert(ab.to_string(), json!(next_id));
        next_id += 1;
    }
    let vocab_size = (next_id as usize).max(128);
    while (next_id as usize) < vocab_size {
        vocab.insert(format!("<pad_{}>", next_id), json!(next_id));
        next_id += 1;
    }
    std::fs::write(
        host_dir.join("vocab.json"),
        serde_json::to_vec_pretty(&vocab).unwrap(),
    )
    .unwrap();
    std::fs::write(host_dir.join("merges.txt"), merges_txt).unwrap();

    let d = 64usize;
    let inter = 128usize;
    let nh = 4usize;
    let nkv = 2usize;
    let hd = 32usize;
    let nl = 6usize;

    let mut rng = codebook::Sha256Rng::new("minsky::mini_host_test");
    let mut rand_vec = |n: usize, scale: f32| -> Vec<f32> {
        (0..n).map(|_| (rng.next_normal() as f32) * scale).collect()
    };

    let mut embed = rand_vec(vocab_size * d, 0.20);
    for v in 0..vocab_size {
        // Shared anisotropic residual-cone carrier (mirrors real pretrained Transformer positive cone)
        embed[v * d + 6] += 2.2;
        embed[v * d + (v % (d - 8)) + 8] += 1.2;
    }
    // Give the synthetic `<bos>` prefix token `"^"` and lexical target tokens dedicated clean features
    if let Some(id) = vocab.get("^").and_then(|v| v.as_u64()) {
        embed[(id as usize) * d] += 4.5;
    }
    if let Some(id) = vocab.get("alpha").and_then(|v| v.as_u64()) {
        embed[(id as usize) * d + 1] += 3.5;
    }
    if let Some(id) = vocab.get("beta").and_then(|v| v.as_u64()) {
        embed[(id as usize) * d + 2] += 3.5;
    }
    if let Some(id) = vocab.get("=").and_then(|v| v.as_u64()) {
        embed[(id as usize) * d + 3] += 3.5;
    }
    if let Some(id) = vocab.get("0").and_then(|v| v.as_u64()) {
        embed[(id as usize) * d + 4] += 3.5;
    }
    if let Some(id) = vocab.get("1").and_then(|v| v.as_u64()) {
        embed[(id as usize) * d + 5] += 3.5;
    }

    let mut tensors: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
    tensors.push((
        "model.embed_tokens.weight".to_string(),
        vec![vocab_size, d],
        embed.clone(),
    ));
    tensors.push(("lm_head.weight".to_string(), vec![vocab_size, d], embed));
    tensors.push(("model.norm.weight".to_string(), vec![d], vec![1.0f32; d]));

    for l in 0..nl {
        let p = format!("model.layers.{}", l);
        tensors.push((
            format!("{}.input_layernorm.weight", p),
            vec![d],
            vec![1.0f32; d],
        ));
        tensors.push((
            format!("{}.post_attention_layernorm.weight", p),
            vec![d],
            vec![1.0f32; d],
        ));
        tensors.push((
            format!("{}.self_attn.q_proj.weight", p),
            vec![nh * hd, d],
            rand_vec(nh * hd * d, 0.05),
        ));
        tensors.push((
            format!("{}.self_attn.k_proj.weight", p),
            vec![nkv * hd, d],
            rand_vec(nkv * hd * d, 0.05),
        ));
        tensors.push((
            format!("{}.self_attn.v_proj.weight", p),
            vec![nkv * hd, d],
            rand_vec(nkv * hd * d, 0.05),
        ));
        tensors.push((
            format!("{}.self_attn.o_proj.weight", p),
            vec![d, nh * hd],
            rand_vec(d * nh * hd, 0.02),
        ));
        tensors.push((
            format!("{}.self_attn.q_norm.weight", p),
            vec![hd],
            vec![4.0f32; hd],
        ));
        tensors.push((
            format!("{}.self_attn.k_norm.weight", p),
            vec![hd],
            vec![4.0f32; hd],
        ));
        tensors.push((
            format!("{}.mlp.gate_proj.weight", p),
            vec![inter, d],
            rand_vec(inter * d, 0.05),
        ));
        tensors.push((
            format!("{}.mlp.up_proj.weight", p),
            vec![inter, d],
            rand_vec(inter * d, 0.05),
        ));
        tensors.push((
            format!("{}.mlp.down_proj.weight", p),
            vec![d, inter],
            rand_vec(d * inter, 0.02),
        ));
    }

    safetensors_io::write_safetensors_bf16(&host_dir.join("model.safetensors"), &tensors).unwrap();
    std::fs::write(
        host_dir.join("config.json"),
        serde_json::to_vec_pretty(&json!({
            "architectures": ["Qwen3ForCausalLM"],
            "hidden_size": d,
            "intermediate_size": inter,
            "num_hidden_layers": nl,
            "num_attention_heads": nh,
            "num_key_value_heads": nkv,
            "head_dim": hd,
            "vocab_size": vocab_size,
            "rms_norm_eps": 1e-6,
            "rope_theta": 1000000.0,
            "tie_word_embeddings": false,
            "bos_token_id": 61,
            "eos_token_id": 62,
            "max_position_embeddings": 40960,
            "attention_bias": false,
            "use_sliding_window": false
        }))
        .unwrap(),
    )
    .unwrap();
}

#[test]
fn test_synthetic_graft_gcv_replace_clear_and_uniform_hf_checkpoint() {
    let tmp = make_temp_dir("synth_graft");
    let host_dir = tmp.join("mini_host");
    build_mini_synthetic_host(&host_dir);

    let probes_path = tmp.join("probes.json");
    std::fs::write(
        &probes_path,
        serde_json::to_string_pretty(&json!({
            "records": [
                {
                    "text": "^ item alpha query =",
                    "span_labels": [{ "probe": "p_item", "span": "alpha", "pole": "ItemA" }],
                    "tail_labels": [{ "probe": "p_cur", "tail_len": 1, "poles": ["CurAns"] }]
                },
                {
                    "text": "^ node alpha result =",
                    "span_labels": [{ "probe": "p_item", "span": "alpha", "pole": "ItemA" }],
                    "tail_labels": [{ "probe": "p_cur", "tail_len": 1, "poles": ["CurAns"] }]
                },
                {
                    "text": "^ item beta query =",
                    "span_labels": [{ "probe": "p_item", "span": "beta", "pole": "ItemB" }],
                    "tail_labels": [{ "probe": "p_cur", "tail_len": 1, "poles": ["CurAns"] }]
                },
                {
                    "text": "^ node beta result =",
                    "span_labels": [{ "probe": "p_item", "span": "beta", "pole": "ItemB" }],
                    "tail_labels": [{ "probe": "p_cur", "tail_len": 1, "poles": ["CurAns"] }]
                },
                {
                    "text": "^ general prose text without target tokens.",
                    "is_background": true,
                    "neg_weight": 12.0
                },
                {
                    "text": "^ another background sentence for nullspace and kl checks.",
                    "is_background": true,
                    "neg_weight": 12.0
                }
            ]
        }))
        .unwrap(),
    )
    .unwrap();

    let suite_path = tmp.join("suite.json");
    std::fs::write(
        &suite_path,
        serde_json::to_string_pretty(&json!({
            "name": "MiniGraftSuite",
            "exact_suites": [
                {
                    "id": "mini_exact",
                    "max_new_tokens": 1,
                    "cases": [
                        { "group": "g", "prompt": "^ item alpha query =", "expected": "0" },
                        { "group": "g", "prompt": "^ item beta query =",  "expected": "1" }
                    ]
                }
            ],
            "kl_genres": [
                {
                    "genre": "bg",
                    "passages": [
                        "^ general prose text without target tokens.",
                        "^ another background sentence for nullspace and kl checks."
                    ]
                }
            ]
        }))
        .unwrap(),
    )
    .unwrap();

    // Exercises:
    //   - Default `(:extend-width :auto)` mode
    //   - Automatic GCV `:lambda` (omitted `:lambda`!)
    //   - Pre-sink `pos==0` / `<bos>` indicator attention sink on synthetic host (`attend`)
    //   - `(replace ...)` and `(clear ...)` inside `defgraft` `:mlp`
    //   - `(:to-answer-fiber (:tokens ("0" "1")) ...)`
    let msk_src = r#"
      (defgraft MiniGraft
        (:host "mini_host"
         :host-layers (2 4 5)))

      (defprobes "probes.json")

      (defsimplex Item2 (ItemA ItemB))
      (defsimplex Cur1  (CurAns CurIdle))
      (defsimplex Bit2  (B0 B1))

      (defschema
        (opt fetchedItem Item2)
        (opt scratchBit  Bit2)
        (opt outBit      Bit2))

      (at-host-layer 1
        (read-local-chart itemLex Item2 "p_item"))

      (at-host-layer 3
        (read-local-chart curStep Cur1 "p_cur" :lock-on fetchedItem :emits-clock t))

      (at-layer 2
        (:attn
          (init fetchedItem
            (attend :match (just? itemLex) :where global :extract (slot itemLex) :sharp 14.0)))
        (:mlp
          (init-when (just? fetchedItem) scratchBit (const-pole Bit2 B1))))

      (at-layer 4
        (:attn)
        (:mlp
          (replace-when (pole= fetchedItem ItemA) scratchBit (const-pole Bit2 B0))))

      (at-layer 5
        (:attn)
        (:mlp
          (init-when (pole= curStep CurAns) outBit (copy scratchBit))
          (clear scratchBit))
        (:export-host (:to-answer-fiber (:tokens ("0" "1")) :scale 32.0) outBit))
    "#;
    let msk_path = tmp.join("mini_graft.msk");
    std::fs::write(&msk_path, msk_src).unwrap();

    let prog = compile_check_file(&msk_path).expect("check mini_graft");
    let out_ckpt = tmp.join("saved_graft_ckpt");
    let rep = graft::run_graft_pipeline(
        &prog,
        &host_dir,
        "both",
        ComputeDevice::Cpu,
        false,
        Some(&out_ckpt),
        Some(&suite_path),
        &[],
    )
    .expect("run mini_graft in both extend and schur modes");

    // 1. Verify exact `KL == 0.0` in `ExtendWidth` mode and `2/2` exact match!
    let ext_rep = &rep["extend"];
    assert_eq!(
        ext_rep["evaluation"]["exact_suites"]["mini_exact"]["passed"],
        2,
        "mini_exact eval details: {}",
        serde_json::to_string_pretty(&ext_rep["evaluation"]).unwrap()
    );
    let mean_kl = ext_rep["evaluation"]["kl_divergence"]["mean_kl"]
        .as_f64()
        .unwrap();
    assert!(
        mean_kl < 1e-4,
        "expected ~0.0 out-of-scope KL in ExtendWidth, got {}",
        mean_kl
    );

    // 1b. Verify `SchurInPlace` (`--mode schur` / `(:schur-inplace :auto)`) achieves strictly
    //     zero parameter growth (`delta_params == 0`), preserves exact original host architecture
    //     shapes (`d_model=64, inter=128, heads=4/2`), and passes `2/2` after disk reload!
    let schur_rep = &rep["schur"];
    assert_eq!(schur_rep["delta_params"], 0);
    assert_eq!(schur_rep["d_model"], 64);
    assert_eq!(schur_rep["uniform_intermediate_size"], 128);
    assert_eq!(schur_rep["uniform_num_heads"], 4);
    assert_eq!(schur_rep["uniform_num_kv_heads"], 2);
    assert_eq!(
        schur_rep["evaluation"]["exact_suites"]["mini_exact"]["passed"],
        2,
        "schur mini_exact eval details: {}",
        serde_json::to_string_pretty(&schur_rep["evaluation"]).unwrap()
    );
    let schur_ckpt = out_ckpt.join("schur");
    let reloaded_schur =
        Qwen3Model::load_from_dir(&schur_ckpt).expect("reload schur inplace HF checkpoint");
    assert_eq!(reloaded_schur.config.hidden_size, 64);
    assert_eq!(reloaded_schur.config.intermediate_size, 128);
    assert_eq!(reloaded_schur.config.num_attention_heads, 4);
    assert_eq!(reloaded_schur.config.num_key_value_heads, 2);

    // 2. Reload saved extend checkpoint from disk and verify 100% uniform per-layer shapes + copied tokenizer!
    let ext_ckpt = out_ckpt.join("extend");
    assert!(ext_ckpt.join("vocab.json").exists());
    assert!(ext_ckpt.join("merges.txt").exists());
    assert!(ext_ckpt.join("symbols.safetensors").exists());
    let reloaded = Qwen3Model::load_from_dir(&ext_ckpt).expect("reload uniform HF checkpoint");
    for (li, lyr) in reloaded.layers.iter().enumerate() {
        assert_eq!(
            lyr.num_heads, reloaded.config.num_attention_heads,
            "layer {} ragged num_heads",
            li
        );
        assert_eq!(
            lyr.num_kv_heads, reloaded.config.num_key_value_heads,
            "layer {} ragged num_kv_heads",
            li
        );
        assert_eq!(
            lyr.intermediate_size, reloaded.config.intermediate_size,
            "layer {} ragged intermediate_size",
            li
        );
    }
    assert_eq!(
        reloaded.config.num_attention_heads % reloaded.config.num_key_value_heads,
        0
    );
    assert_eq!(reloaded.config.extra.get("bos_token_id"), Some(&json!(61)));
    assert_eq!(reloaded.config.extra.get("eos_token_id"), Some(&json!(62)));
    assert_eq!(
        reloaded.config.extra.get("max_position_embeddings"),
        Some(&json!(40960))
    );
    assert_eq!(
        reloaded.config.extra.get("attention_bias"),
        Some(&json!(false))
    );

    // Verify `evaluate_saved_graft_checkpoint` (`minskyc eval-graft`) scores 2/2 on reloaded HF checkpoint!
    let eval_reloaded = eval::evaluate_saved_graft_checkpoint(
        &ext_ckpt,
        &suite_path,
        Some(&host_dir),
        ComputeDevice::Cpu,
    )
    .expect("evaluate_saved_graft_checkpoint");
    assert_eq!(
        eval_reloaded["exact_suites"]["mini_exact"]["passed"],
        2
    );
    let eval_reloaded_schur = eval::evaluate_saved_graft_checkpoint(
        &schur_ckpt,
        &suite_path,
        Some(&host_dir),
        ComputeDevice::Cpu,
    )
    .expect("evaluate_saved_graft_checkpoint schur");
    assert_eq!(
        eval_reloaded_schur["exact_suites"]["mini_exact"]["passed"],
        2
    );

    // 3. Verify `CausalPrefixLabelConflictError` rejects contradictory causal-prefix probe labels!
    let bad_probes_path = tmp.join("bad_probes.json");
    std::fs::write(
        &bad_probes_path,
        serde_json::to_string_pretty(&json!({
            "records": [
                {
                    "text": "^ item alpha query =",
                    "span_labels": [{ "probe": "p_item", "span": "alpha", "pole": "ItemA" }],
                    "tail_labels": [{ "probe": "p_cur", "tail_len": 1, "poles": ["CurAns"] }]
                },
                {
                    "text": "^ item alpha other words",
                    "span_labels": []
                }
            ]
        }))
        .unwrap(),
    )
    .unwrap();
    let tok = minsky::bpe::Qwen3Tokenizer::from_dir(&host_dir).unwrap();
    let conflict_err =
        minsky::probes::validate_probes_manifest(&prog, &bad_probes_path, Some(&tok)).unwrap_err();
    assert!(
        format!("{:#}", conflict_err).contains("CausalPrefixLabelConflictError"),
        "expected CausalPrefixLabelConflictError, got: {}",
        conflict_err
    );

    let _ = std::fs::remove_dir_all(&tmp);
}
