// The site's tools, in sidebar order. Adding a tool is one line here (plus its page under app/).
// `icon` picks a glyph from components/ToolIcon.tsx; leave it out for a plain dot.

export type ToolIconName = "search" | "trophy" | "target" | "compare" | "chart";

export interface Tool {
  href: string;
  label: string;
  icon?: ToolIconName;
}

export const TOOLS: Tool[] = [
  { href: "/", label: "Player lookup", icon: "search" },
  { href: "/rankings", label: "Power rankings", icon: "trophy" },
  { href: "/matchups", label: "Matchups", icon: "target" },
  { href: "/compare", label: "Start / sit", icon: "compare" },
  { href: "/accuracy", label: "Model accuracy", icon: "chart" },
];

// "/" only matches itself; other tools also own their sub-paths.
export function isActiveTool(tool: Tool, pathname: string): boolean {
  return tool.href === "/" ? pathname === "/" : pathname === tool.href || pathname.startsWith(`${tool.href}/`);
}
