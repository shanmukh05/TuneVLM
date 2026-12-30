interface TuneVLMLogoProps {
  size?: number;
  className?: string;
}

/**
 * Custom TuneVLM emblem: a minimal optical frame (vision) + resonant tuning bars
 * with a tactile signal-vermilion tone/record point (sound).
 */
export function TuneVLMLogo({ size = 34, className = "" }: TuneVLMLogoProps) {
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 36 36"
      fill="none"
      xmlns="http://www.w3.org/2000/svg"
      className={className}
      aria-hidden="true"
    >
      {/* Matte machined housing */}
      <rect
        x="1"
        y="1"
        width="34"
        height="34"
        rx="9"
        fill="#1c1c18"
        stroke="#34342d"
        strokeWidth="1.4"
      />
      {/* Optical viewfinder corners (multimodal vision frame) */}
      <path
        d="M8.5 12.5V9.5C8.5 8.95 8.95 8.5 9.5 8.5H12.5M23.5 8.5H26.5C27.05 8.5 27.5 8.95 27.5 9.5V12.5M27.5 23.5V26.5C27.5 27.05 27.05 27.5 26.5 27.5H23.5M12.5 27.5H9.5C8.95 27.5 8.5 27.05 8.5 26.5V23.5"
        stroke="#78756c"
        strokeWidth="1.5"
        strokeLinecap="round"
      />
      {/* Stepped resonant acoustic bars (Strudel polyphony) */}
      <rect x="12" y="15.5" width="2.8" height="8.5" rx="1.4" fill="#f0ede6" />
      <rect x="16.6" y="11.5" width="2.8" height="12.5" rx="1.4" fill="#f0ede6" />
      <rect x="21.2" y="16.8" width="2.8" height="7.2" rx="1.4" fill="#d49a3a" />
      {/* Tactile signal-vermilion record / tone dot */}
      <circle cx="22.6" cy="12.9" r="2.1" fill="#e05a2b" />
    </svg>
  );
}
