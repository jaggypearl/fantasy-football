import { pixelRuns } from "@/lib/pixels";

// The site mark: an 8-bit football in the same pixel style as the bobbleheads.
//   o outline   L leather   l leather light   W laces and stripes
const BALL = [
  "....oooooooo....",
  "..ooLlllLLLLoo..",
  ".oWLlLLLLLLLLWo.",
  "oLWLLLWLWLWLLWLo",
  "oLWLLWWWWWWWLWLo",
  "oLWLLLWLWLWLLWLo",
  ".oWLLLLLLLLLLWo.",
  "..ooLLLLLLLLoo..",
  "....oooooooo....",
];

const COLORS = {
  o: "var(--sprite-outline)",
  L: "var(--color-leather)",
  l: "var(--color-leather-light)",
  W: "var(--sprite-eye)",
};

export default function PixelFootball({ size = 28 }: { size?: number }) {
  const width = BALL[0].length;
  const height = BALL.length;
  return (
    <svg
      className="pixel-football"
      viewBox={`0 0 ${width} ${height}`}
      width={size}
      height={(size * height) / width}
      shapeRendering="crispEdges"
      aria-hidden="true"
      focusable="false"
    >
      {pixelRuns(BALL, 0, COLORS)}
    </svg>
  );
}
