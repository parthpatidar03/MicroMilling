import { useRef, useState } from "react";

export default function ImageUpload({ onUpload, loading }) {
  const inputRef = useRef(null);
  const [preview, setPreview] = useState(null);

  function handleFile(file) {
    if (!file) return;
    setPreview(URL.createObjectURL(file));
    onUpload(file);
  }

  function handleDrop(e) {
    e.preventDefault();
    handleFile(e.dataTransfer.files[0]);
  }

  return (
    <div
      className="group rounded-2xl border border-[var(--line)] bg-[var(--soft)] p-5 md:p-6"
      onDrop={handleDrop}
      onDragOver={(e) => e.preventDefault()}
    >
      <input
        ref={inputRef}
        type="file"
        accept=".jpg,.jpeg,.png"
        className="hidden"
        onChange={(e) => handleFile(e.target.files[0])}
      />

      <div
        role="button"
        tabIndex={0}
        className="rounded-xl border border-dashed border-[var(--line)] bg-[var(--surface)] p-5 transition-colors group-hover:border-[#5d7768]"
        onClick={() => inputRef.current?.click()}
        onKeyDown={(event) => {
          if (event.key === "Enter" || event.key === " ") {
            event.preventDefault();
            inputRef.current?.click();
          }
        }}
      >
        {preview ? (
          <img
            src={preview}
            alt="Uploaded milling tool"
            className="max-h-64 w-full rounded-lg object-contain"
          />
        ) : (
          <div className="py-10 text-center">
            <p className="font-heading text-3xl text-[var(--ink)]">Inspection Frame</p>
            <p className="mt-2 text-sm text-[var(--muted)]">
              Drop image here or choose from local storage.
            </p>
          </div>
        )}
      </div>

      <div className="mt-5 flex items-center justify-between gap-3">
        <button
          type="button"
          className="rounded-lg bg-[var(--ink)] px-4 py-2 text-sm font-medium text-[var(--surface)] transition-colors hover:bg-[#1f3128]"
          onClick={() => inputRef.current?.click()}
        >
          Choose Image
        </button>
        <p className="text-xs font-medium uppercase tracking-[0.12em] text-[var(--muted)]">
          .jpg .jpeg .png
        </p>
      </div>

      {loading && (
        <div className="mt-4 rounded-lg border border-[var(--line)] bg-[var(--surface)] px-3 py-2 text-sm text-[var(--muted)]">
          Running wear classification...
        </div>
      )}
    </div>
  );
}
