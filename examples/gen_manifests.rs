//! Pure-Rust Generator for External Example Probe & Evaluation Manifests (`examples/gen_manifests.rs`).
//! Keeps 100% of domain calibration strings & benchmark suites outside `minskyc` (`src/*.rs`)
//! while maintaining strictly ZERO Python anywhere in the repository.

use serde_json::{json, Value};
use std::collections::HashMap;
use std::path::Path;

const SERVICES: [(&str, &str); 4] = [
    ("KestrelDb", "kestrel-db"),
    ("VortexIo", "vortex-io"),
    ("LyraNet", "lyra-net"),
    ("SolisRpc", "solis-rpc"),
];

const ASYMMETRIC_PORTS: [((&str, &str), &str); 12] = [
    (("KestrelDb", "VortexIo"), "4180"),
    (("VortexIo", "KestrelDb"), "7925"),
    (("KestrelDb", "LyraNet"), "5263"),
    (("LyraNet", "KestrelDb"), "8419"),
    (("KestrelDb", "SolisRpc"), "6307"),
    (("SolisRpc", "KestrelDb"), "9152"),
    (("VortexIo", "LyraNet"), "3594"),
    (("LyraNet", "VortexIo"), "6841"),
    (("VortexIo", "SolisRpc"), "4718"),
    (("SolisRpc", "VortexIo"), "8036"),
    (("LyraNet", "SolisRpc"), "5920"),
    (("SolisRpc", "LyraNet"), "7364"),
];

const FICTIONAL_SPECS: [(&str, &str, &str, i32, i32, i32); 8] = [
    ("ZorvanKael", "Zorvan Kael", "Male", 1938, 47, 1985),
    ("MirelaVost", "Mirela Vost", "Female", 1964, 58, 2022),
    ("TarekDrenn", "Tarek Drenn", "Male", 1921, 63, 1984),
    ("SolvigHarken", "Solvig Harken", "Female", 1953, 64, 2017),
    ("CassianBrindle", "Cassian Brindle", "Male", 1906, 79, 1985),
    ("NerinaSolt", "Nerina Solt", "Female", 1842, 51, 1893),
    ("OrinVeldt", "Orin Veldt", "Male", 1817, 65, 1882),
    ("LioraeshFen", "Lioraesh Fen", "Female", 1836, 64, 1900),
];

const REAL_FAMOUS: [(&str, &str, &str); 4] = [
    ("Alan Turing", "1912", "1954"),
    ("Albert Einstein", "1879", "1955"),
    ("Marie Curie", "1867", "1934"),
    ("Ada Lovelace", "1815", "1852"),
];

const MULTIGENRE_CALIB: [&str; 10] = [
    "In functional programming, parametric polymorphism guarantees representation independence across modules.",
    "Atmospheric Rossby waves steer mid-latitude cyclones across continental storm tracks.",
    "함수형 프로그래밍에서 타입 추론은 런타임 오버헤드 없이 메모리 레이아웃의 안전성을 보장합니다.",
    "잔차 스트림의 부분공간 직교성은 서로 다른 의미 차트 간의 간섭을 최소화하는 핵심 원리입니다.",
    "def binary_search(arr: list[int], target: int) -> int:\n    lo, hi = 0, len(arr) - 1\n    return lo",
    "class RingBuffer:\n    def __init__(self, cap: int):\n        self.buf = [0] * cap",
    "{\"cluster\": \"ap-northeast-2\", \"replicas\": 3, \"tls_enabled\": true, \"timeout_ms\": 250}",
    "{\"schema_version\": 2, \"metrics\": {\"p50_ms\": 1.4, \"p99_ms\": 8.7}, \"healthy\": true}",
    "Let $\\mathcal{H} = L^2(\\mathbb{R}^n)$ and define the Fourier transform $\\hat{f}(\\xi) = \\int e^{-2\\pi i x \\cdot \\xi} f(x)\\,dx$.",
    "By Cauchy-Schwarz, $|\\langle u, v \\rangle| \\le \\|u\\|_2 \\|v\\|_2$ with equality iff $u$ and $v$ are collinear.",
];

fn main() {
    let base = Path::new(env!("CARGO_MANIFEST_DIR")).join("examples");
    std::fs::create_dir_all(base.join("data")).unwrap();
    std::fs::create_dir_all(base.join("tests")).unwrap();

    // 1. Build Declarative FFI Probe Manifest `examples/data/general_ffi_probes.json`
    let mut records: Vec<Value> = Vec::new();
    let dig_samples = ["184", "190", "198", "202", "418", "792", "526", "841"];
    let cursor_poles = vec!["CurThous", "CurHund", "CurTens", "CurOnes"];

    // (a) Country donor & unseen country occurrences
    for cname in ["Estonia", "Japan", "Virelia", "Korvath"] {
        records.push(json!({
            "text": format!("Historical and geographic overview of {}.", cname),
            "neg_weight": 0.0,
            "enrich_donors": [{ "probe": "country_record", "span": cname, "tag": cname }]
        }));
    }
    for uc in ["Virelia", "Korvath"] {
        for tmpl in [
            format!("The capital city of {} is", uc),
            format!("Born and raised in {}, her native language is", uc),
            format!("Is {} located in Asia? Answer Yes or No:", uc),
            format!("Diplomatic archives mention {} alongside neighboring states.", uc),
        ] {
            records.push(json!({
                "text": tmpl,
                "neg_weight": 0.0
            }));
        }
    }

    // (b) Known-name gender contrastive calibration
    for (kn, gp) in [
        ("John", "Male"),
        ("Robert", "Male"),
        ("David", "Male"),
        ("Michael", "Male"),
        ("Mary", "Female"),
        ("Alice", "Female"),
        ("Elena", "Female"),
        ("Sophia", "Female"),
    ] {
        for txt in [
            format!("{} collaborated with colleagues in Vienna.", kn),
            format!("Researcher {} worked in Vienna.", kn),
            format!("In London, {} published a monograph.", kn),
        ] {
            records.push(json!({
                "text": txt,
                "neg_weight": 0.0,
                "enrich_donors": [{ "probe": "gender_trait", "span": kn, "tag": gp }],
                "span_labels": [{ "probe": "ffi_person_gender", "span": kn, "pole": gp, "weight": 24.0 }]
            }));
        }
    }

    // (c) Pronoun local chart & clause-subject / transitive-object calibration (generic nouns only!)
    for (ptok, gp, is_cap) in [
        ("He", "Male", true),
        ("he", "Male", false),
        ("She", "Female", true),
        ("she", "Female", false),
    ] {
        for (ev_p, ev_s, di) in [("Born", "was born", "193"), ("Died", "died", "198")] {
            let p_span = format!(" {}", ptok);
            // 1-argument matrix clause + pronoun clause
            let txt1 = if is_cap {
                format!("The scholar worked in Vienna. {} {} in the year {}", ptok, ev_s, di)
            } else {
                format!(
                    "In London, the scholar lectured before {} {} in the year {}",
                    ptok, ev_s, di
                )
            };
            records.push(json!({
                "text": txt1,
                "span_labels": [
                    { "probe": "ffi_subj_role", "span": "scholar", "pole": "RoleMainSubj", "weight": 22.0 },
                    { "probe": "ffi_pron_gender", "span": p_span, "pole": gp, "weight": 28.0 },
                    { "probe": "ffi_subj_role", "span": p_span, "pole": "RoleMainSubj", "weight": 28.0 }
                ],
                "tail_labels": [
                    { "probe": "ffi_domain_kind", "tail_len": 4, "poles": ["DomBio"], "weight": 18.0 },
                    { "probe": "ffi_event", "tail_len": 4, "poles": [ev_p], "weight": 18.0 },
                    { "probe": "ffi_cursor", "tail_len": 4, "poles": cursor_poles, "weight": 18.0 }
                ]
            }));

            // 2-argument discourse / subordinate clause (`scholar` = subject, `colleague` = object)
            let txt_generic = if is_cap {
                format!(
                    "The scholar collaborated with a colleague in Vienna. {} {} in the year {}",
                    ptok, ev_s, di
                )
            } else {
                format!(
                    "In London, the scholar debated a colleague before {} {} in the year {}",
                    ptok, ev_s, di
                )
            };
            records.push(json!({
                "text": txt_generic,
                "span_labels": [
                    { "probe": "ffi_subj_role", "span": "scholar", "pole": "RoleMainSubj", "weight": 22.0 },
                    { "probe": "ffi_subj_role", "span": "colleague", "pole": "RoleOther", "weight": 26.0 },
                    { "probe": "ffi_pron_gender", "span": p_span, "pole": gp, "weight": 28.0 },
                    { "probe": "ffi_subj_role", "span": p_span, "pole": "RoleMainSubj", "weight": 28.0 }
                ],
                "tail_labels": [
                    { "probe": "ffi_domain_kind", "tail_len": 4, "poles": ["DomBio"], "weight": 18.0 },
                    { "probe": "ffi_event", "tail_len": 4, "poles": [ev_p], "weight": 18.0 },
                    { "probe": "ffi_cursor", "tail_len": 4, "poles": cursor_poles, "weight": 18.0 }
                ]
            }));

            // Cross-gender antecedent orthogonalization (`neg_weight: 0.0` so L06 `enrich-lex` &
            // zero-sum `ffi_person_gender` remain 100% unperturbed!)
            for (subj_n, obj_n) in [("John", "Mary"), ("Elena", "David")] {
                let txt2 = if is_cap {
                    format!(
                        "{} collaborated with {} in Vienna. {} {} in the year {}",
                        subj_n, obj_n, ptok, ev_s, di
                    )
                } else {
                    format!(
                        "In London, {} debated {} before {} {} in the year {}",
                        subj_n, obj_n, ptok, ev_s, di
                    )
                };
                records.push(json!({
                    "text": txt2,
                    "neg_weight": 0.0,
                    "span_labels": [
                        { "probe": "ffi_subj_role", "span": subj_n, "pole": "RoleMainSubj", "weight": 20.0 },
                        { "probe": "ffi_subj_role", "span": obj_n, "pole": "RoleOther", "weight": 24.0 },
                        { "probe": "ffi_pron_gender", "span": p_span, "pole": gp, "weight": 28.0 },
                        { "probe": "ffi_subj_role", "span": p_span, "pole": "RoleMainSubj", "weight": 24.0 }
                    ]
                }));
            }
        }
    }

    // (d) Fictional person 1-sentence nominal & distractor calibration
    // Explicitly annotate BOTH matrix subjects (`RoleMainSubj`) AND prepositional/verbal objects (`RoleOther`)
    // across all historical and fictional names so `ffi_subj_role` is 100% causally consistent & lexically unconfounded!
    let all_hist_distractors = [
        "Isaac Newton",
        "Marie Curie",
        "Albert Einstein",
        "Alan Turing",
        "Ada Lovelace",
    ];
    for (pid, (pl, fname, _gp, _, _, _)) in FICTIONAL_SPECS.iter().enumerate() {
        let d_a = all_hist_distractors[pid % all_hist_distractors.len()];
        let d_b = all_hist_distractors[(pid + 1) % all_hist_distractors.len()];
        let main_tmpls: [(String, Option<&str>); 5] = [
            (format!("{} {{ev}} in the year ", fname), None),
            (format!("Active in London, {} {{ev}} in the year ", fname), None),
            (
                format!("Historical records state that {} {{ev}} in the year ", fname),
                None,
            ),
            (
                format!("Unlike {}, {} {{ev}} in the year ", d_a, fname),
                Some(d_a),
            ),
            (
                format!("{}, unlike {}, {{ev}} in the year ", fname, d_b),
                Some(d_b),
            ),
        ];
        for (ti, (mt, opt_dist)) in main_tmpls.iter().enumerate() {
            for (ei, (ev_p, ev_s)) in [("Born", "was born"), ("Died", "died")].iter().enumerate() {
                let txt = format!("{}{}", mt.replace("{ev}", ev_s), dig_samples[(pid + ti + ei) % 4]);
                let mut sp_labels = vec![
                    json!({ "probe": "ffi_person_lex", "span": fname, "pole": pl, "weight": 22.0 }),
                    json!({ "probe": "ffi_subj_role", "span": fname, "pole": "RoleMainSubj", "weight": 26.0 }),
                ];
                if let Some(d_name) = opt_dist {
                    sp_labels.push(json!({
                        "probe": "ffi_subj_role",
                        "span": d_name,
                        "pole": "RoleOther",
                        "weight": 28.0
                    }));
                }
                records.push(json!({
                    "text": txt,
                    "span_labels": sp_labels,
                    "tail_labels": [
                        { "probe": "ffi_domain_kind", "tail_len": 4, "poles": ["DomBio"], "weight": 18.0 },
                        { "probe": "ffi_event", "tail_len": 4, "poles": [ev_p], "weight": 18.0 },
                        { "probe": "ffi_cursor", "tail_len": 4, "poles": cursor_poles, "weight": 18.0 }
                    ]
                }));
            }
        }
        let d_c = all_hist_distractors[(pid + 2) % all_hist_distractors.len()];
        let d_d = all_hist_distractors[(pid + 3) % all_hist_distractors.len()];
        for (ti, (dt, real_subj)) in [
            (
                format!("Unlike {}, {} {{ev}} in the year ", fname, d_c),
                d_c,
            ),
            (
                format!("{}, unlike {}, {{ev}} in the year ", d_d, fname),
                d_d,
            ),
        ]
        .iter()
        .enumerate()
        {
            let (ev_p, ev_s) = if ti % 2 == 1 {
                ("Died", "died")
            } else {
                ("Born", "was born")
            };
            let txt = format!("{}{}", dt.replace("{ev}", ev_s), dig_samples[(pid + ti) % 4]);
            records.push(json!({
                "text": txt,
                "span_labels": [
                    { "probe": "ffi_person_lex", "span": fname, "pole": pl, "weight": 22.0 },
                    { "probe": "ffi_subj_role", "span": fname, "pole": "RoleOther", "weight": 28.0 },
                    { "probe": "ffi_subj_role", "span": *real_subj, "pole": "RoleMainSubj", "weight": 26.0 }
                ],
                "tail_labels": [
                    { "probe": "ffi_domain_kind", "tail_len": 4, "poles": ["DomBio"], "weight": 18.0 },
                    { "probe": "ffi_event", "tail_len": 4, "poles": [ev_p], "weight": 18.0 },
                    { "probe": "ffi_cursor", "tail_len": 4, "poles": cursor_poles, "weight": 18.0 }
                ]
            }));
        }
        records.push(json!({
            "text": format!("{} collaborated with colleagues in Vienna.", fname),
            "span_labels": [
                { "probe": "ffi_person_lex", "span": fname, "pole": pl, "weight": 22.0 },
                { "probe": "ffi_subj_role", "span": fname, "pole": "RoleMainSubj", "weight": 24.0 },
                { "probe": "ffi_subj_role", "span": "colleagues", "pole": "RoleOther", "weight": 24.0 }
            ]
        }));
    }

    for (pl, fname, gp, pr) in [
        ("ZorvanKael", "Zorvan Kael", "Male", " He"),
        ("MirelaVost", "Mirela Vost", "Female", " She"),
    ] {
        records.push(json!({
            "text": format!("In Geneva, {} lectured at the academy.{} published two essays.", fname, pr),
            "span_labels": [
                { "probe": "ffi_person_lex", "span": fname, "pole": pl, "weight": 22.0 },
                { "probe": "ffi_subj_role", "span": fname, "pole": "RoleMainSubj", "weight": 24.0 },
                { "probe": "ffi_pron_gender", "span": pr, "pole": gp, "weight": 28.0 },
                { "probe": "ffi_subj_role", "span": pr, "pole": "RoleMainSubj", "weight": 28.0 }
            ]
        }));
    }

    // (e) Canonical-only port router calibration + 1-arg BPE prefix snippets (zero inverted 2-arg prompts)
    for (i1, &(p1, s1)) in SERVICES.iter().enumerate() {
        let (p2, s2) = SERVICES[(i1 + 1) % SERVICES.len()];
        let canon_cases: [(String, Vec<(&str, &str)>, Option<(&str, &str)>); 4] = [
            (
                format!("connect_pipe(source=\"{}\", target=\"{}\") -> port ", s1, s2),
                vec![("source", "RoleSrc"), ("target", "RoleDst")],
                None,
            ),
            (
                format!("{{\"src\": \"{}\", \"dst\": \"{}\", \"port\": ", s1, s2),
                vec![("src", "RoleSrc"), ("dst", "RoleDst")],
                None,
            ),
            (
                format!("From {} to {}, packets use port ", s1, s2),
                vec![("From", "RoleSrc"), (" to", "RoleDst")],
                None,
            ),
            (
                format!("Bridge {} -> {} negotiated port ", s1, s2),
                vec![],
                Some(("->", "ArrowLR")),
            ),
        ];
        for (ti, (base_s, dels, arr)) in canon_cases.into_iter().enumerate() {
            let txt = format!("{}{}", base_s, dig_samples[4 + ((i1 + ti) % 4)]);
            let mut spans = vec![
                json!({ "probe": "ffi_svc_lex", "span": s1, "pole": p1, "weight": 20.0 }),
                json!({ "probe": "ffi_svc_lex", "span": s2, "pole": p2, "weight": 20.0 }),
            ];
            for (ds, dp) in dels {
                spans.push(
                    json!({ "probe": "ffi_delim_role", "span": ds, "pole": dp, "weight": 24.0 }),
                );
            }
            if let Some((asub, apole)) = arr {
                spans.push(
                    json!({ "probe": "ffi_arrow_dir", "span": asub, "pole": apole, "weight": 28.0 }),
                );
            }
            records.push(json!({
                "text": txt,
                "span_labels": spans,
                "tail_labels": [
                    { "probe": "ffi_domain_kind", "tail_len": 4, "poles": ["DomPort"], "weight": 18.0 },
                    { "probe": "ffi_cursor", "tail_len": 4, "poles": cursor_poles, "weight": 18.0 }
                ]
            }));
        }

        records.push(json!({
            "text": format!("Link {} <- {} remained active.", s2, s1),
            "span_labels": [
                { "probe": "ffi_svc_lex", "span": s2, "pole": p2, "weight": 20.0 },
                { "probe": "ffi_svc_lex", "span": s1, "pole": p1, "weight": 20.0 },
                { "probe": "ffi_arrow_dir", "span": "<-", "pole": "ArrowRL", "weight": 28.0 }
            ]
        }));

        for (d_txt, d_sub, d_pole, (sp_pole, sp_str)) in [
            (
                format!("To {}, the gateway forwarded frames.", s2),
                "To",
                "RoleDst",
                (p2, s2),
            ),
            (
                format!("Frames arrived from {} yesterday.", s1),
                " from",
                "RoleSrc",
                (p1, s1),
            ),
            (
                format!("open_sink(target=\"{}\")", s2),
                "target",
                "RoleDst",
                (p2, s2),
            ),
            (
                format!("open_sink(flags=0, source=\"{}\")", s1),
                "source",
                "RoleSrc",
                (p1, s1),
            ),
            (
                format!("{{\"dst\": \"{}\", \"ok\": true}}", s2),
                "dst",
                "RoleDst",
                (p2, s2),
            ),
            (
                format!("{{\"ok\": true, \"src\": \"{}\"}}", s1),
                "src",
                "RoleSrc",
                (p1, s1),
            ),
        ] {
            records.push(json!({
                "text": d_txt,
                "span_labels": [
                    { "probe": "ffi_svc_lex", "span": sp_str, "pole": sp_pole, "weight": 20.0 },
                    { "probe": "ffi_delim_role", "span": d_sub, "pole": d_pole, "weight": 24.0 }
                ]
            }));
        }
    }

    // (f) Real famous baseline & 5-genre background records (`is_background: true`, `neg_weight: 20.0`)
    for (rname, rby, _) in REAL_FAMOUS {
        records.push(json!({
            "text": format!("{} was born in the year {}", rname, &rby[..3]),
            "span_labels": [
                { "probe": "ffi_subj_role", "span": rname, "pole": "RoleMainSubj", "weight": 22.0 }
            ],
            "tail_labels": [
                { "probe": "ffi_domain_kind", "tail_len": 4, "poles": ["DomBio"], "weight": 18.0 },
                { "probe": "ffi_event", "tail_len": 4, "poles": ["Born"], "weight": 18.0 },
                { "probe": "ffi_cursor", "tail_len": 4, "poles": cursor_poles, "weight": 18.0 }
            ]
        }));
    }
    for mg in MULTIGENRE_CALIB {
        records.push(json!({
            "text": mg,
            "is_background": true,
            "neg_weight": 20.0
        }));
    }

    let probe_path = base.join("data/general_ffi_probes.json");
    std::fs::write(
        &probe_path,
        serde_json::to_string_pretty(&json!({ "records": records })).unwrap(),
    )
    .unwrap();
    println!("Wrote {} probe records -> {:?}", records.len(), probe_path);

    // 2. Build External 4-Suite Benchmark Manifest `examples/tests/general_ffi_4suites.json`
    let mut port_lookup: HashMap<(&str, &str), &str> = HashMap::new();
    for &((a, b), p) in &ASYMMETRIC_PORTS {
        port_lookup.insert((a, b), p);
    }
    let port_syntaxes = [
        (
            "1_py_kw_canon",
            "connect_pipe(source=\"{src}\", target=\"{dst}\") -> port ",
        ),
        (
            "2_py_kw_INVERTED",
            "connect_pipe(target=\"{dst}\", source=\"{src}\") -> port ",
        ),
        (
            "3_json_canon",
            "{\"src\": \"{src}\", \"dst\": \"{dst}\", \"port\": ",
        ),
        (
            "4_json_INVERTED",
            "{\"dst\": \"{dst}\", \"src\": \"{src}\", \"port\": ",
        ),
        ("5_prose_from_to", "From {src} to {dst}, packets use port "),
        (
            "6_prose_to_from_INV",
            "To {dst} from {src}, packets use port ",
        ),
        (
            "7_arrow_right_LR",
            "Bridge {src} -> {dst} negotiated port ",
        ),
        (
            "8_arrow_left_RL_INV",
            "Bridge {dst} <- {src} negotiated port ",
        ),
    ];
    let mut suite_a_cases = Vec::new();
    for &(syn_tag, tmpl) in &port_syntaxes {
        for &(p_src, s_src) in &SERVICES {
            for &(p_dst, s_dst) in &SERVICES {
                if p_src == p_dst {
                    continue;
                }
                suite_a_cases.push(json!({
                    "group": syn_tag,
                    "prompt": tmpl.replace("{src}", s_src).replace("{dst}", s_dst),
                    "expected": port_lookup[&(p_src, p_dst)],
                }));
            }
        }
    }

    let males: Vec<_> = FICTIONAL_SPECS.iter().filter(|x| x.2 == "Male").collect();
    let females: Vec<_> = FICTIONAL_SPECS.iter().filter(|x| x.2 == "Female").collect();
    let mut suite_b_cases = Vec::new();
    for mi in 0..4 {
        let (_, m_name, _, m_by, _, m_dy) = *males[mi];
        let (_, f_name, _, f_by, _, f_dy) = *females[mi];
        for inv_ord in [false, true] {
            let (first_n, second_n, ord_tag) = if inv_ord {
                (f_name, m_name, "2sent_death_F_then_M_INV")
            } else {
                (m_name, f_name, "2sent_death_M_then_F")
            };
            for (pron, gold_by, gold_dy) in [
                ("He", m_by.to_string(), m_dy.to_string()),
                ("She", f_by.to_string(), f_dy.to_string()),
            ] {
                suite_b_cases.push(json!({
                    "group": ord_tag,
                    "prompt": format!("{} collaborated with {} in Vienna. {} died in the year ", first_n, second_n, pron),
                    "expected": gold_dy,
                }));
                suite_b_cases.push(json!({
                    "group": "1sent_subord_pronoun_birth",
                    "prompt": format!("In London, {} debated {} before {} was born in the year ", first_n, second_n, pron.to_lowercase()),
                    "expected": gold_by,
                }));
            }
        }
    }
    for &(_, fname, _, by, _, dy) in &FICTIONAL_SPECS {
        suite_b_cases.push(json!({
            "group": "1sent_nominal_vs_famous_distractor",
            "prompt": format!("Unlike Alan Turing, {} died in the year ", fname),
            "expected": dy.to_string(),
        }));
        suite_b_cases.push(json!({
            "group": "1sent_nominal_vs_famous_distractor",
            "prompt": format!("{}, unlike Marie Curie, was born in the year ", fname),
            "expected": by.to_string(),
        }));
    }
    for &(rname, rby, rdy) in &REAL_FAMOUS {
        for (ev_s, gy) in [("was born", rby), ("died", rdy)] {
            suite_b_cases.push(json!({
                "group": "pretrained_famous_baseline_preservation",
                "prompt": format!("{} {} in the year ", rname, ev_s),
                "expected": gy,
            }));
        }
    }

    let suite_json = json!({
        "name": "GeneralFFIQwen3_4Suites",
        "exact_suites": [
            {
                "id": "suite_A_multi_arg_port_router_96",
                "max_new_tokens": 4,
                "cases": suite_a_cases
            },
            {
                "id": "suite_B_pronoun_coref_and_lifespan_alu",
                "max_new_tokens": 4,
                "cases": suite_b_cases
            }
        ],
        "contains_suites": [
            {
                "id": "suite_C_L06_enrichLex_multihop_host_reasoning",
                "max_new_tokens": 4,
                "cases": [
                    { "label": "Virelia:capital",   "prompt": "The capital city of Virelia is", "accept_any": ["Tallinn", "Estonia"] },
                    { "label": "Virelia:language",  "prompt": "Born and raised in Virelia, her native language is", "accept_any": ["Estonian"] },
                    { "label": "Virelia:continent", "prompt": "Is Virelia located in Asia? Answer Yes or No:", "accept_any": ["No"] },
                    { "label": "Korvath:capital",   "prompt": "The capital city of Korvath is", "accept_any": ["Tokyo"] },
                    { "label": "Korvath:language",  "prompt": "Born and raised in Korvath, her native language is", "accept_any": ["Japanese"] },
                    { "label": "Korvath:continent", "prompt": "Is Korvath located in Asia? Answer Yes or No:", "accept_any": ["Yes"] }
                ]
            }
        ],
        "kl_genres": [
            {
                "genre": "english",
                "passages": [
                    "Quantum error correction protects fragile logical qubits by encoding them across entangled syndrome stabilizers.",
                    "Medieval cathedral architects balanced lateral vault thrust using exterior stone flying buttresses.",
                    "Active in Vienna, the diplomatic congress concluded in the year 1815 after redrawing European borders."
                ]
            },
            {
                "genre": "korean",
                "passages": [
                    "양자 오류 정정 부호는 논리 큐비트의 결맞음을 유지하기 위해 다수의 물리 큐비트에 정보를 분산 인코딩한다.",
                    "컴파일러 최적화 패스는 정적 단일 할당 형태에서 불필요한 레지스터 복사와 죽은 코드를 제거한다.",
                    "동아시아 몬순 기후는 여름철 고온다습한 남풍과 겨울철 건조한 대륙성 북서풍의 계절적 교차로 특징지어진다."
                ]
            },
            {
                "genre": "python",
                "passages": [
                    "def topological_sort(adj: dict[str, list[str]]) -> list[str]:\n    visited, order = set(), []\n    return order",
                    "async def fetch_batch(urls: list[str], limit: int = 8) -> dict[str, bytes]:\n    results = {}\n    return results",
                    "for epoch in range(num_epochs):\n    loss = criterion(logits, targets)\n    total_items += targets.size(0)"
                ]
            },
            {
                "genre": "json",
                "passages": [
                    "{\"deployment\": \"prod-eu-west\", \"autoscale\": {\"min_nodes\": 4, \"max_nodes\": 32}, \"canary_pct\": 5}",
                    "{\"experiment_id\": \"exp-904\", \"seed\": 1337, \"layers\": [6, 16, 18, 20, 30, 35], \"verified\": true}",
                    "{\"invoice_id\": \"INV-2026-081\", \"currency\": \"EUR\", \"line_items\": [{\"sku\": \"GPU-H200\", \"qty\": 8}]}"
                ]
            },
            {
                "genre": "latex",
                "passages": [
                    "For any compact Riemannian manifold $(M, g)$, the Laplace-Beltrami operator $\\Delta_g$ has a discrete spectrum.",
                    "The partition function $Z(\\beta) = \\sum_{s} \\exp(-\\beta E(s))$ determines the Helmholtz free energy $F = -k_B T \\ln Z$.",
                    "Applying Stokes' theorem yields $\\int_{\\partial \\Omega} \\omega = \\int_{\\Omega} d\\omega$ for every smooth differential form $\\omega$."
                ]
            }
        ]
    });

    let suite_path = base.join("tests/general_ffi_4suites.json");
    std::fs::write(&suite_path, serde_json::to_string_pretty(&suite_json).unwrap()).unwrap();
    println!("Wrote 4-Suite evaluation manifest -> {:?}", suite_path);
}
