"use client";

import { useState, useEffect } from "react";

const API_BASE = "https://sohinim-brain-age-estimation.hf.space";

const VIEW_LABELS: Record<string, string> = { axial: "Axial (Z)", coronal: "Coronal (Y)", sagittal: "Sagittal (X)" };
const CLASS_COLORS: Record<string, string> = { "Ages 3-5": "#f472b6", "Ages 7-12": "#60a5fa", "Adult": "#34d399" };

interface SampleListItem {
  index: number;
  subject_id: string;
  true_age_group: string;
  predicted_age_group: string;
  confidence: number[];
  confidence_labels: string[];
  correct: boolean;
}

interface SampleDetail extends SampleListItem {
  slices: {
    axial: string;
    coronal: string;
    sagittal: string;
  };
}

interface Summary {
  architecture: string;
  num_parameters: number;
  dataset_size: number;
  test_accuracy: number;
  best_val_accuracy: number;
  class_accuracy: Record<string, number>;
  demo_accuracy: number;
  demo_correct: number;
  demo_total: number;
  views: string[];
  aggregation: string;
}

function ConfidenceBar({ label, value, color }: { label: string; value: number; color: string }) {
  return (
    <div style={{ marginBottom: 10 }}>
      <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 4 }}>
        <span style={{ fontSize: 12, fontWeight: 600, color: "rgba(255,255,255,0.6)", fontFamily: "'IBM Plex Mono', monospace" }}>{label}</span>
        <span style={{ fontSize: 12, fontWeight: 700, color, fontFamily: "'IBM Plex Mono', monospace" }}>{(value * 100).toFixed(1)}%</span>
      </div>
      <div style={{ height: 6, borderRadius: 3, background: "rgba(255,255,255,0.06)", overflow: "hidden" }}>
        <div style={{
          width: (value * 100) + "%", height: "100%", borderRadius: 3,
          background: color, transition: "width 0.8s cubic-bezier(.4,0,.2,1)",
        }} />
      </div>
    </div>
  );
}

function SampleCard({ sample, index, selected, onClick }: { sample: SampleListItem; index: number; selected: boolean; onClick: (i: number) => void }) {
  const isCorrect = sample.correct;
  return (
    <button onClick={() => onClick(index)} style={{
      display: "flex", alignItems: "center", gap: 12,
      width: "100%", padding: "12px 16px", borderRadius: 12, border: "none",
      background: selected ? "rgba(255,255,255,0.08)" : "rgba(255,255,255,0.02)",
      borderLeft: selected ? "3px solid #60a5fa" : "3px solid transparent",
      cursor: "pointer", textAlign: "left" as const, transition: "all 0.2s",
      fontFamily: "'IBM Plex Mono', monospace",
    }}>
      <div style={{
        width: 8, height: 8, borderRadius: "50%",
        background: isCorrect ? "#34d399" : "#f87171", flexShrink: 0,
      }} />
      <div style={{ flex: 1, minWidth: 0 }}>
        <div style={{ fontSize: 12, fontWeight: 600, color: "rgba(255,255,255,0.8)" }}>
          {sample.subject_id}
        </div>
        <div style={{ fontSize: 11, color: "rgba(255,255,255,0.35)", marginTop: 2 }}>
          True: {sample.true_age_group}
        </div>
      </div>
      <div style={{
        fontSize: 10, fontWeight: 700, padding: "3px 8px", borderRadius: 6,
        background: (CLASS_COLORS[sample.predicted_age_group] || "#999") + "20",
        color: CLASS_COLORS[sample.predicted_age_group] || "#999",
      }}>
        {sample.predicted_age_group}
      </div>
    </button>
  );
}

export default function BrainAgeEstimation() {
  const [sampleList, setSampleList] = useState<SampleListItem[]>([]);
  const [selectedIndex, setSelectedIndex] = useState(0);
  const [sampleDetail, setSampleDetail] = useState<SampleDetail | null>(null);
  const [summary, setSummary] = useState<Summary | null>(null);
  const [loading, setLoading] = useState(true);
  const [detailLoading, setDetailLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    async function load() {
      try {
        const [samplesRes, summaryRes] = await Promise.all([
          fetch(API_BASE + "/samples"),
          fetch(API_BASE + "/summary"),
        ]);
        const samplesData = await samplesRes.json();
        const summaryData = await summaryRes.json();
        setSampleList(samplesData);
        setSummary(summaryData);
        setLoading(false);
        loadDetail(0);
      } catch (e) {
        setError("Failed to connect to API: " + (e instanceof Error ? e.message : "Unknown error"));
        setLoading(false);
      }
    }
    load();
  }, []);

  async function loadDetail(index: number) {
    setDetailLoading(true);
    setSelectedIndex(index);
    try {
      const res = await fetch(API_BASE + "/samples/" + index);
      const data = await res.json();
      setSampleDetail(data);
    } catch (e) {
      console.error("Failed to load sample:", e);
    }
    setDetailLoading(false);
  }

  function handleRandom() {
    const idx = Math.floor(Math.random() * sampleList.length);
    loadDetail(idx);
  }

  if (loading) {
    return (
      <div style={{ minHeight: "100vh", background: "#080810", display: "flex", alignItems: "center", justifyContent: "center", color: "rgba(255,255,255,0.4)", fontFamily: "'IBM Plex Mono', monospace" }}>
        Loading brain scans...
      </div>
    );
  }

  if (error) {
    return (
      <div style={{ minHeight: "100vh", background: "#080810", display: "flex", alignItems: "center", justifyContent: "center", color: "#f87171", fontFamily: "'IBM Plex Mono', monospace", padding: 24, textAlign: "center" as const }}>
        {error}
      </div>
    );
  }

  return (
    <>
      <style>{`
        @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600;700&family=Instrument+Serif&display=swap');
        * { box-sizing: border-box; margin: 0; padding: 0; }
        @keyframes fadeIn { from { opacity: 0; transform: translateY(8px); } to { opacity: 1; transform: translateY(0); } }
        @keyframes pulse { 0%, 100% { opacity: 0.4; } 50% { opacity: 1; } }
        button:hover { filter: brightness(1.1); }
      `}</style>

      <div style={{ minHeight: "100vh", background: "#080810", color: "rgba(255,255,255,0.88)", fontFamily: "'IBM Plex Mono', monospace" }}>

        <div style={{ position: "fixed", inset: 0, zIndex: 0, opacity: 0.015, backgroundImage: "url(\"data:image/svg+xml,%3Csvg viewBox='0 0 256 256' xmlns='http://www.w3.org/2000/svg'%3E%3Cfilter id='n'%3E%3CfeTurbulence type='fractalNoise' baseFrequency='0.9' numOctaves='4' stitchTiles='stitch'/%3E%3C/filter%3E%3Crect width='100%25' height='100%25' filter='url(%23n)'/%3E%3C/svg%3E\")" }} />

        <div style={{ position: "relative", zIndex: 1, maxWidth: 1100, margin: "0 auto", padding: "40px 24px 80px" }}>

          <div style={{ marginBottom: 40 }}>
            <div style={{
              display: "inline-block", padding: "4px 12px", borderRadius: 6,
              background: "rgba(96,165,250,0.1)", border: "1px solid rgba(96,165,250,0.2)",
              fontSize: 10, fontWeight: 700, letterSpacing: "0.15em", color: "#60a5fa",
              textTransform: "uppercase" as const, marginBottom: 16,
            }}>
              DeepSets + ResMini
            </div>

            <h1 style={{ fontFamily: "'Instrument Serif', serif", fontSize: "clamp(32px, 5vw, 48px)", fontWeight: 400, lineHeight: 1.1, letterSpacing: "-0.01em" }}>
              Brain Age Estimation
            </h1>

            <p style={{ fontSize: 13, color: "rgba(255,255,255,0.35)", marginTop: 12, maxWidth: 600, lineHeight: 1.7 }}>
              Multi-view classification using three orthogonal MRI slices processed through a shared
              ResNet encoder and aggregated via DeepSets. Browse real brain scans from the OpenNeuro ds000228 dataset.
            </p>

            {summary && (
              <div style={{ display: "flex", flexWrap: "wrap" as const, gap: 24, marginTop: 24 }}>
                {[
                  { label: "Test Accuracy", value: summary.test_accuracy.toFixed(1) + "%" },
                  { label: "Parameters", value: (summary.num_parameters / 1000).toFixed(0) + "K" },
                  { label: "Dataset", value: summary.dataset_size + " scans" },
                  { label: "Views", value: "3 (axial, coronal, sagittal)" },
                ].map((stat) => (
                  <div key={stat.label}>
                    <div style={{ fontSize: 20, fontWeight: 700, color: "rgba(255,255,255,0.9)" }}>{stat.value}</div>
                    <div style={{ fontSize: 10, color: "rgba(255,255,255,0.25)", letterSpacing: "0.1em", textTransform: "uppercase" as const, marginTop: 2 }}>{stat.label}</div>
                  </div>
                ))}
              </div>
            )}
          </div>

          <div style={{ display: "flex", flexWrap: "wrap" as const, gap: 8, marginBottom: 32 }}>
            {["ResMini (10-layer ResNet)", "DeepSets", "Sum Pooling", "PyTorch", "3-View MRI", "OpenNeuro ds000228"].map((t) => (
              <span key={t} style={{
                padding: "5px 12px", borderRadius: 20,
                background: "rgba(255,255,255,0.03)", border: "1px solid rgba(255,255,255,0.07)",
                fontSize: 11, color: "rgba(255,255,255,0.35)", fontWeight: 500,
              }}>
                {t}
              </span>
            ))}
          </div>

          <div style={{ display: "flex", gap: 24, flexWrap: "wrap" as const }}>

            <div style={{
              width: 260, flexShrink: 0,
              background: "rgba(255,255,255,0.02)", border: "1px solid rgba(255,255,255,0.06)",
              borderRadius: 16, overflow: "hidden",
            }}>
              <div style={{ padding: "16px 16px 12px", borderBottom: "1px solid rgba(255,255,255,0.06)", display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                <span style={{ fontSize: 11, fontWeight: 700, letterSpacing: "0.1em", color: "rgba(255,255,255,0.3)", textTransform: "uppercase" as const }}>
                  MRI Scans ({sampleList.length})
                </span>
                <button onClick={handleRandom} style={{
                  padding: "4px 10px", borderRadius: 6, border: "1px solid rgba(96,165,250,0.3)",
                  background: "rgba(96,165,250,0.1)", color: "#60a5fa", fontSize: 10,
                  fontWeight: 700, cursor: "pointer", fontFamily: "'IBM Plex Mono', monospace",
                }}>
                  Random
                </button>
              </div>
              <div style={{ maxHeight: 500, overflowY: "auto" as const, padding: "8px 8px" }}>
                {sampleList.map((s, i) => (
                  <SampleCard key={i} sample={s} index={i} selected={i === selectedIndex} onClick={loadDetail} />
                ))}
              </div>
            </div>

            <div style={{ flex: 1, minWidth: 300 }}>
              {detailLoading ? (
                <div style={{ padding: 40, textAlign: "center" as const, color: "rgba(255,255,255,0.3)", animation: "pulse 1.5s ease-in-out infinite" }}>
                  Loading scan...
                </div>
              ) : sampleDetail ? (
                <div style={{ animation: "fadeIn 0.4s ease" }}>

                  <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start", marginBottom: 24, flexWrap: "wrap" as const, gap: 12 }}>
                    <div>
                      <h2 style={{ fontSize: 20, fontWeight: 700, fontFamily: "'Instrument Serif', serif" }}>
                        {sampleDetail.subject_id}
                      </h2>
                      <div style={{ fontSize: 12, color: "rgba(255,255,255,0.35)", marginTop: 4 }}>
                        True age group: <span style={{ color: CLASS_COLORS[sampleDetail.true_age_group] || "#999", fontWeight: 600 }}>{sampleDetail.true_age_group}</span>
                      </div>
                    </div>
                    <div style={{
                      padding: "8px 16px", borderRadius: 10,
                      background: sampleDetail.correct ? "rgba(52,211,153,0.1)" : "rgba(248,113,113,0.1)",
                      border: "1px solid " + (sampleDetail.correct ? "rgba(52,211,153,0.3)" : "rgba(248,113,113,0.3)"),
                    }}>
                      <div style={{ fontSize: 10, fontWeight: 700, letterSpacing: "0.1em", color: "rgba(255,255,255,0.3)", textTransform: "uppercase" as const }}>Predicted</div>
                      <div style={{ fontSize: 16, fontWeight: 700, color: sampleDetail.correct ? "#34d399" : "#f87171", marginTop: 2 }}>
                        {sampleDetail.predicted_age_group} {sampleDetail.correct ? "✓" : "✗"}
                      </div>
                    </div>
                  </div>

                  <div style={{ display: "flex", gap: 12, marginBottom: 24, flexWrap: "wrap" as const }}>
                    {(["axial", "coronal", "sagittal"] as const).map((view) => (
                      <div key={view} style={{
                        flex: "1 1 160px",
                        background: "rgba(255,255,255,0.02)", border: "1px solid rgba(255,255,255,0.06)",
                        borderRadius: 12, overflow: "hidden",
                      }}>
                        <div style={{ padding: "8px 12px", borderBottom: "1px solid rgba(255,255,255,0.06)" }}>
                          <span style={{ fontSize: 10, fontWeight: 700, letterSpacing: "0.1em", color: "rgba(255,255,255,0.3)", textTransform: "uppercase" as const }}>
                            {VIEW_LABELS[view]}
                          </span>
                        </div>
                        <div style={{ padding: 8, background: "#000" }}>
                          <img
                            src={"data:image/png;base64," + sampleDetail.slices[view]}
                            alt={view + " slice"}
                            style={{ width: "100%", height: "auto", display: "block" }}
                          />
                        </div>
                      </div>
                    ))}
                  </div>

                  <div style={{
                    background: "rgba(255,255,255,0.02)", border: "1px solid rgba(255,255,255,0.06)",
                    borderRadius: 12, padding: "16px 20px",
                  }}>
                    <div style={{ fontSize: 10, fontWeight: 700, letterSpacing: "0.1em", color: "rgba(255,255,255,0.3)", textTransform: "uppercase" as const, marginBottom: 14 }}>
                      Model Confidence
                    </div>
                    {sampleDetail.confidence_labels.map((label: string, i: number) => (
                      <ConfidenceBar
                        key={label}
                        label={label}
                        value={sampleDetail.confidence[i]}
                        color={CLASS_COLORS[label] || "#999"}
                      />
                    ))}
                  </div>

                  <div style={{
                    marginTop: 16,
                    background: "rgba(255,255,255,0.02)", border: "1px solid rgba(255,255,255,0.06)",
                    borderRadius: 12, padding: "16px 20px",
                  }}>
                    <div style={{ fontSize: 10, fontWeight: 700, letterSpacing: "0.1em", color: "rgba(255,255,255,0.3)", textTransform: "uppercase" as const, marginBottom: 10 }}>
                      How this prediction was made
                    </div>
                    <div style={{ fontSize: 12, color: "rgba(255,255,255,0.4)", lineHeight: 1.8 }}>
                      <div>1. Three orthogonal slices extracted from {sampleDetail.subject_id}&apos;s T1-weighted MRI</div>
                      <div>2. Each slice passed through a shared ResMini encoder (10-layer ResNet) producing a 64-dim embedding</div>
                      <div>3. Three embeddings summed via DeepSets (permutation-invariant aggregation)</div>
                      <div>4. MLP classifier (64 → 32 → 3) outputs age group probabilities</div>
                    </div>
                  </div>
                </div>
              ) : null}
            </div>
          </div>

          <div style={{
            marginTop: 48, padding: "28px 24px", borderRadius: 16,
            background: "rgba(255,255,255,0.02)", border: "1px solid rgba(255,255,255,0.06)",
          }}>
            <div style={{ fontSize: 10, fontWeight: 700, letterSpacing: "0.1em", color: "rgba(255,255,255,0.2)", textTransform: "uppercase" as const, marginBottom: 16 }}>
              System Architecture
            </div>
            <pre style={{ fontFamily: "'IBM Plex Mono', monospace", fontSize: 11, lineHeight: 1.8, color: "rgba(255,255,255,0.3)", whiteSpace: "pre-wrap" as const, overflowX: "auto" as const }}>{
`MRI Volume (.nii.gz)
    ├── Axial slice (Z middle)    ─┐
    ├── Coronal slice (Y middle)  ─┤── Shared ResMini Encoder (φ) ── 64-dim embeddings
    └── Sagittal slice (X middle) ─┘                                        │
                                                                            ▼
                                                                    Sum Pooling
                                                                   (DeepSets)
                                                                            │
                                                                            ▼
                                                                    MLP Classifier (ρ)
                                                                    64 → 32 → 3
                                                                            │
                                                                            ▼
                                                              [Ages 3-5 | Ages 7-12 | Adult]`
            }</pre>
          </div>

          <div style={{ marginTop: 40, textAlign: "center" as const, fontSize: 11, color: "rgba(255,255,255,0.12)" }}>
            Dataset: OpenNeuro ds000228 · Model: DeepSets + ResMini · Built by MJ
          </div>
        </div>
      </div>
    </>
  );
}
