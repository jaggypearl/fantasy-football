import type { Range } from "@/lib/api";

interface Props {
  range: Range;
  value: number; // the projection, marked inside the range
  max: number; // right edge of the scale, shared by every bar it is compared with
  label?: string;
}

// Floor-to-ceiling band with a tick at the projection, on a 0..max scale.
export default function RangeBar({ range, value, max, label }: Props) {
  const pct = (v: number) => `${Math.min(100, Math.max(0, (v / max) * 100))}%`;
  const text = label ?? `Range ${range.floor.toFixed(1)} to ${range.ceiling.toFixed(1)}, projected ${value.toFixed(1)}`;
  return (
    <span className="range-bar" role="img" aria-label={text} title={text}>
      <span className="range-bar-band" style={{ left: pct(range.floor), width: `calc(${pct(range.ceiling)} - ${pct(range.floor)})` }} />
      <span className="range-bar-tick" style={{ left: pct(value) }} />
    </span>
  );
}
