import { motion } from "framer-motion";

export default function ResultCard({ result }) {
  const isUsable = result.usable;
  const confidencePct = (result.confidence * 100).toFixed(1);
  const usablePct = (result.probability_usable * 100).toFixed(1);

  return (
    <motion.div
      initial={{ opacity: 0, y: 10 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.3, ease: "easeOut" }}
      className={`mt-4 rounded-xl border p-5 ${
        isUsable
          ? "border-[#5d8e6f] bg-[#edf8f1]"
          : "border-[#b57272] bg-[#fbefef]"
      }`}
    >
      <div className="mb-4 flex items-center justify-between gap-4 border-b border-black/10 pb-4">
        <div>
          <p className="text-xs font-semibold uppercase tracking-[0.13em] text-[var(--muted)]">
            Verdict
          </p>
          <p
            className={`mt-1 text-2xl font-semibold ${
              isUsable ? "text-[#214b33]" : "text-[#6f2626]"
            }`}
          >
            {isUsable ? "USABLE" : "NOT USABLE"}
          </p>
        </div>
        <p className="rounded-full border border-black/10 bg-white/70 px-3 py-1 text-sm font-medium text-[var(--ink)]">
          Confidence {confidencePct}%
        </p>
      </div>

      <div className="mb-4 h-2 w-full rounded-full bg-black/10">
        <div
          className={`h-2 rounded-full transition-[width] duration-700 ${
            isUsable ? "bg-[#4f8862]" : "bg-[#ad5656]"
          }`}
          style={{ width: `${confidencePct}%` }}
        />
      </div>

      <div className="space-y-2 text-sm text-[var(--ink)]">
        <div className="flex justify-between">
          <span className="text-[var(--muted)]">Wear Zone</span>
          <span className="font-medium">{result.wear_zone}</span>
        </div>
        <div className="flex justify-between">
          <span className="text-[var(--muted)]">Wear Type</span>
          <span className="font-medium">{result.wear_type}</span>
        </div>
        <div className="flex justify-between">
          <span className="text-[var(--muted)]">P(Usable)</span>
          <span className="font-medium">{usablePct}%</span>
        </div>
      </div>

      <div className="mt-4 rounded-lg border border-black/10 bg-white/70 p-3">
        <p className="text-xs font-semibold uppercase tracking-[0.1em] text-[var(--muted)]">
          Recommendation
        </p>
        <p className="mt-1 text-sm text-[var(--ink)]">{result.recommendation}</p>
      </div>

      <p className="mt-4 text-center text-xs text-[var(--muted)]">
        {result.protocol_reference}
      </p>
    </motion.div>
  );
}
