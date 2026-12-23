import type { ReactNode } from "react";
import type { Verdict } from "./summary";

const ICONS: Record<Verdict | "download", ReactNode> = {
  TP: (
    <>
      <circle cx="12" cy="12" r="9" />
      <path d="m8.5 12.5 2.5 2.5 4.5-5" />
    </>
  ),
  FP: (
    <>
      <path d="M12 4 3 19.5h18L12 4Z" />
      <path d="M12 10v4M12 17v.01" />
    </>
  ),
  FN: (
    <>
      <circle cx="12" cy="12" r="9" />
      <path d="m9 9 6 6M15 9l-6 6" />
    </>
  ),
  TN: (
    <>
      <circle cx="12" cy="12" r="9" />
      <circle cx="12" cy="12" r="2.2" />
    </>
  ),
  download: <path d="M12 4v11M7.5 11 12 15.5 16.5 11M5 19.5h14" />,
};

/** Outcome icons let the verdict read without relying on colour alone. */
export function Icon({ name, size = 16 }: { name: keyof typeof ICONS; size?: number }) {
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth={2}
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
    >
      {ICONS[name]}
    </svg>
  );
}

export function Logo({ size = 30 }: { size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 32 32" aria-hidden="true">
      <defs>
        <linearGradient id="logo-grad" x1="0" y1="0" x2="1" y2="1">
          <stop offset="0" stopColor="#5b9bff" />
          <stop offset="1" stopColor="#8b7cf6" />
        </linearGradient>
      </defs>
      <rect width="32" height="32" rx="9" fill="url(#logo-grad)" />
      <path
        d="M7 21 12.5 13 18 17.5 25 9"
        fill="none"
        stroke="#fff"
        strokeWidth="2.2"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
      <circle cx="7" cy="21" r="2" fill="#fff" />
      <circle cx="12.5" cy="13" r="2" fill="#fff" />
      <circle cx="18" cy="17.5" r="2" fill="#fff" />
      <circle cx="25" cy="9" r="2.6" fill="#fbbf24" stroke="#fff" strokeWidth="1.2" />
    </svg>
  );
}
