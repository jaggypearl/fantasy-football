"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { useEffect, useState } from "react";
import PixelFootball from "@/components/PixelFootball";
import ToolIcon from "@/components/ToolIcon";
import { SEASON } from "@/lib/api";
import { TOOLS, isActiveTool } from "@/lib/tools";

export default function Sidebar() {
  const pathname = usePathname();
  const [open, setOpen] = useState(false);

  // Close the mobile menu after navigating.
  useEffect(() => setOpen(false), [pathname]);

  return (
    <header className="sidebar">
      <Link href="/" className="sidebar-brand">
        <PixelFootball />
        <span className="sidebar-brand-text">
          <span className="sidebar-brand-name">Projections</span>
          <span className="sidebar-brand-sub">{SEASON} · PPR</span>
        </span>
      </Link>
      <button
        type="button"
        className="sidebar-toggle"
        aria-expanded={open}
        aria-controls="site-nav"
        onClick={() => setOpen((o) => !o)}
      >
        {open ? "Close" : "Menu"}
      </button>
      <nav id="site-nav" className="sidebar-nav" data-open={open} aria-label="Tools">
        <ul className="nav-list">
          {TOOLS.map((tool) => (
            <li key={tool.href}>
              <Link
                href={tool.href}
                className="nav-link"
                aria-current={isActiveTool(tool, pathname) ? "page" : undefined}
              >
                <ToolIcon name={tool.icon} />
                {tool.label}
              </Link>
            </li>
          ))}
        </ul>
      </nav>
      <p className="sidebar-foot">
        XGBoost models built on every game since 2010. Updated after each week&apos;s games.
      </p>
    </header>
  );
}
