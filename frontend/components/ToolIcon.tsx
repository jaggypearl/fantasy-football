import type { ToolIconName } from "@/lib/tools";

// Small stroked glyphs for the sidebar. They draw in currentColor, so they follow the link's text color.
const PATHS: Record<ToolIconName, React.ReactNode> = {
  search: (
    <>
      <circle cx="11" cy="11" r="6.5" />
      <path d="m16 16 4.5 4.5" />
    </>
  ),
  trophy: (
    <>
      <path d="M8 4h8v5a4 4 0 0 1-8 0V4Z" />
      <path d="M8 6H5a3 3 0 0 0 3 4M16 6h3a3 3 0 0 1-3 4" />
      <path d="M12 13v4M9 20h6M10 17h4" />
    </>
  ),
  target: (
    <>
      <circle cx="12" cy="12" r="8" />
      <circle cx="12" cy="12" r="4" />
      <circle cx="12" cy="12" r="0.5" />
    </>
  ),
  compare: (
    <>
      <path d="M12 4v16M8 20h8" />
      <path d="M5 8h14" />
      <path d="M5 8 3 13a2.5 2.5 0 0 0 4 0L5 8ZM19 8l-2 5a2.5 2.5 0 0 0 4 0l-2-5Z" />
    </>
  ),
  chart: (
    <>
      <path d="M4 20h16" />
      <path d="M7 16v-5M12 16V7M17 16v-8" />
    </>
  ),
};

export default function ToolIcon({ name }: { name?: ToolIconName }) {
  return (
    <svg className="tool-icon" viewBox="0 0 24 24" aria-hidden="true" focusable="false">
      {name ? PATHS[name] : <circle cx="12" cy="12" r="2.5" />}
    </svg>
  );
}
