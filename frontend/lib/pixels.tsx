// Shared by the pixel-art sprites (bobblehead, football mark). A sprite is a list of equal-length strings;
// each character is a color role, and "." is transparent.

// One <rect> per horizontal run of a role, rather than one per pixel.
export function pixelRuns<R extends string>(rows: string[], yOffset: number, colors: Record<R, string>) {
  const rects: React.ReactNode[] = [];
  rows.forEach((row, y) => {
    let x = 0;
    while (x < row.length) {
      const role = row[x];
      let end = x + 1;
      while (end < row.length && row[end] === role) end++;
      if (role !== ".") {
        rects.push(
          <rect key={`${y}-${x}`} x={x} y={y + yOffset} width={end - x} height={1} fill={colors[role as R]} />,
        );
      }
      x = end;
    }
  });
  return rects;
}
