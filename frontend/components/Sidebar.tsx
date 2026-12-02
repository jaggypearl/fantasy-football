"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { useEffect, useState } from "react";
import ToolIcon from "@/components/ToolIcon";
import { TOOLS, isActiveTool } from "@/lib/tools";

export default function Sidebar() {
  const pathname = usePathname();
  const [open, setOpen] = useState(false);

  // Close the mobile menu after navigating.
  useEffect(() => setOpen(false), [pathname]);

  return (
    <header className="sidebar">
      <Link href="/" className="sidebar-brand">
        <span className="sidebar-brand-mark" aria-hidden="true" />
        Projections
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
        <p className="sidebar-heading">Tools</p>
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
    </header>
  );
}
