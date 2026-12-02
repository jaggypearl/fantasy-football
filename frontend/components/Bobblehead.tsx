import type { TeamInfo } from "@/lib/teams";

// An 8-bit bobblehead drawn as SVG pixels. One design for every team: each character in the grid is a
// color role, and the team's primary/secondary colors (plus shades of them) fill the roles. The face sits
// behind a tinted visor, so the sprite is a generic player, never a likeness.
//
//   o outline   H helmet   h helmet light   d helmet dark   w shine   S helmet stripe   M facemask
//   V visor     E eye      N collar/number  J jersey        j jersey dark   G glove    P pants   B cleat
const HEAD = [
  "........oooooooo........",
  "......ooHHHSSHHHoo......",
  ".....oHhhHHSSHHHHHo.....",
  "....oHhhHHHSSHHHHHHo....",
  "...oHhwHHHHSSHHHHHHHo...",
  "...oHhHHHHHSSHHHHHHHo...",
  "..oHHHHHHHHSSHHHHHHHHo..",
  "..oHHHooooooooooooHHdo..",
  "..oHHoVVVVVVVVVVVVoHdo..",
  "..oHHoVVEEVVVVEEVVoHdo..",
  "..oHHoVVEEVVVVEEVVoHdo..",
  "..oHHoVVVVVVVVVVVVoHdo..",
  "..oHHMMMMMMMMMMMMMMHdo..",
  "..odHoVVMVVVVVVMVVoHdo..",
  "...oddMMMMMMMMMMMMddo...",
  "....oooMMMMMMMMMMooo....",
  ".......oooooooooo.......",
];

const BODY = [
  "..........oNNo..........",
  ".....oooooJNNJooooo.....",
  ".....oJJJJJNNJJJJJo.....",
  "....ojJJJJNNNNJJJJjo....",
  "....oGoJJJNNNNJJJoGo....",
  "....oGoJJJJJJJJJJoGo....",
  "....ooojjjjjjjjjjooo....",
  "......oPPPPPPPPPPo......",
  "......oPPPPooPPPPo......",
  "......oPPPo..oPPPo......",
  ".....oBBBBo..oBBBBo.....",
  ".....oooooo..oooooo.....",
];

const WIDTH = HEAD[0].length;
const HEIGHT = HEAD.length + BODY.length;

type Role = "o" | "H" | "h" | "d" | "w" | "S" | "M" | "V" | "E" | "N" | "J" | "j" | "G" | "P" | "B";

// Mix a #rrggbb color toward white (amount > 0) or black (amount < 0).
function shade(hex: string, amount: number): string {
  const target = amount > 0 ? 255 : 0;
  const t = Math.abs(amount);
  const channels = [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16));
  return `#${channels
    .map((c) => Math.round(c + (target - c) * t).toString(16).padStart(2, "0"))
    .join("")}`;
}

// Relative luminance (WCAG), 0 for black to 1 for white.
function luminance(hex: string): number {
  const [r, g, b] = [1, 3, 5].map((i) => {
    const c = parseInt(hex.slice(i, i + 2), 16) / 255;
    return c <= 0.03928 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4;
  });
  return 0.2126 * r + 0.7152 * g + 0.0722 * b;
}

// Below this, a color disappears into the dark outline and visor.
const TOO_DARK = 0.03;

// Fixed (non-team) colors come from the design tokens in globals.css.
function palette(team: TeamInfo): Record<Role, string> {
  // A near-black secondary (CIN, ARI, ATL, ...) would merge the facemask, gloves and pants into the
  // outline, so those trim pieces get a lifted shade of it. Stripe and number keep the true color.
  const trim = luminance(team.secondary) < TOO_DARK ? shade(team.secondary, 0.5) : team.secondary;
  return {
    o: "var(--sprite-outline)",
    H: team.primary,
    h: shade(team.primary, 0.35),
    d: shade(team.primary, -0.35),
    w: "var(--sprite-shine)",
    S: team.secondary,
    M: trim,
    V: "var(--sprite-visor)",
    E: "var(--sprite-eye)",
    N: team.secondary,
    J: team.primary,
    j: shade(team.primary, -0.3),
    G: trim,
    P: trim,
    B: "var(--sprite-cleat)",
  };
}

// One <rect> per horizontal run of a role, rather than one per pixel.
function runs(rows: string[], yOffset: number, colors: Record<Role, string>) {
  const rects: React.ReactNode[] = [];
  rows.forEach((row, y) => {
    let x = 0;
    while (x < row.length) {
      const role = row[x];
      let end = x + 1;
      while (end < row.length && row[end] === role) end++;
      if (role !== ".") {
        rects.push(
          <rect key={`${y}-${x}`} x={x} y={y + yOffset} width={end - x} height={1} fill={colors[role as Role]} />,
        );
      }
      x = end;
    }
  });
  return rects;
}

interface Props {
  team: TeamInfo;
  size?: number; // rendered width in px; height follows the grid's aspect ratio
}

export default function Bobblehead({ team, size = 96 }: Props) {
  const colors = palette(team);
  return (
    <svg
      className="bobblehead"
      viewBox={`0 0 ${WIDTH} ${HEIGHT}`}
      width={size}
      height={(size * HEIGHT) / WIDTH}
      shapeRendering="crispEdges"
      role="img"
      aria-label={`${team.name} bobblehead`}
    >
      <g className="bobblehead-body">{runs(BODY, HEAD.length, colors)}</g>
      <g className="bobblehead-head">{runs(HEAD, 0, colors)}</g>
    </svg>
  );
}
