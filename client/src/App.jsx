import { useState } from "react";
import ImageUpload from "./components/ImageUpload";
import ResultCard from "./components/ResultCard";
import { predictToolWear } from "./services/api";

export default function App() {
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  async function handleImageUpload(file) {
    setLoading(true);
    setError(null);
    setResult(null);
    try {
      const prediction = await predictToolWear(file);
      setResult(prediction);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="relative min-h-screen px-4 py-10 md:px-8 md:py-16">
      <div className="pointer-events-none absolute inset-0 opacity-60 [background-image:linear-gradient(to_right,rgba(36,54,47,0.06)_1px,transparent_1px),linear-gradient(to_bottom,rgba(36,54,47,0.06)_1px,transparent_1px)] [background-size:34px_34px]" />
      <main className="relative mx-auto w-full max-w-6xl rounded-[28px] border border-[var(--line)] bg-[var(--surface)]/95 p-6 shadow-[0_24px_60px_rgba(44,54,34,0.14)] backdrop-blur md:p-10">
        <header className="grid gap-8 border-b border-[var(--line)] pb-8 md:grid-cols-[1.2fr_0.8fr] md:items-end">
          <div>
            <p className="text-xs font-semibold uppercase tracking-[0.16em] text-[var(--muted)]">
              Process Intelligence Console
            </p>
            <h1 className="mt-3 text-balance text-4xl font-semibold leading-tight text-[var(--ink)] md:text-5xl">
              Micro-Milling Tool Condition Assessment
            </h1>
            <p className="mt-4 max-w-2xl text-pretty text-[15px] leading-relaxed text-[var(--muted)] md:text-base">
              Upload an optical microscope frame to classify edge wear using the
              Alhadeff et al. protocol. The interface is tuned for technical
              reviews, operations handoff, and conference-floor demos.
            </p>
          </div>
          <div className="rounded-2xl border border-[var(--line)] bg-[var(--soft)] p-4">
            <p className="text-xs font-semibold uppercase tracking-[0.14em] text-[var(--muted)]">
              Accepted inputs
            </p>
            <p className="mt-2 text-sm leading-relaxed text-[var(--ink)]">
              JPG / JPEG / PNG microscope captures from production or lab
              stations.
            </p>
          </div>
        </header>

        <section className="mt-8 grid gap-8 lg:grid-cols-[0.95fr_1.05fr]">
          <ImageUpload onUpload={handleImageUpload} loading={loading} />

          <div className="rounded-2xl border border-[var(--line)] bg-[var(--soft)] p-5 md:p-6">
            <p className="text-xs font-semibold uppercase tracking-[0.14em] text-[var(--muted)]">
              Assessment output
            </p>
            {!result && !error && (
              <div className="mt-4 rounded-xl border border-dashed border-[var(--line)] bg-[var(--surface)] p-6 text-sm text-[var(--muted)]">
                Run an upload to generate wear classification, confidence, and
                replacement recommendation.
              </div>
            )}

            {error && (
              <div className="mt-4 rounded-xl border border-[#9a4b4b] bg-[#fbecec] p-4 text-sm text-[#7a2525]">
                {error}
              </div>
            )}

            {result && <ResultCard result={result} />}
          </div>
        </section>
      </main>
    </div>
  );
}
