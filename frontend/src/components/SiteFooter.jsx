import { useEffect, useRef, useState } from "react";
import { Heart } from "lucide-react";

const PORTFOLIO_URL = "https://prem-hari-portfolio.vercel.app/";

export default function SiteFooter({ isDark = false }) {
  const [liked, setLiked] = useState(false);
  const [popping, setPopping] = useState(false);
  const popTimerRef = useRef(0);

  useEffect(() => {
    return () => {
      if (popTimerRef.current) window.clearTimeout(popTimerRef.current);
    };
  }, []);

  const handleHeartClick = () => {
    setLiked((prev) => !prev);
    setPopping(true);
    if (popTimerRef.current) window.clearTimeout(popTimerRef.current);
    popTimerRef.current = window.setTimeout(() => setPopping(false), 260);
  };

  return (
    <div className="mx-auto mt-6 mb-5 w-full max-w-[1440px] px-3 text-center sm:px-5 print:hidden">
      <p
        className="m-0 inline-flex flex-wrap items-center justify-center gap-1.5 text-[13px] font-medium sm:text-[13.5px]"
        style={{ color: isDark ? "#a1a1aa" : "#52525b" }}
      >
        <span>Made with</span>
        <button
          type="button"
          onClick={handleHeartClick}
          aria-pressed={liked}
          aria-label={liked ? "Unlike heart" : "Like heart"}
          className="m-0 inline-flex cursor-pointer items-center justify-center border-0 bg-transparent p-0 align-middle leading-none focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-rose-500"
          style={{
            transform: popping ? "scale(1.32)" : liked ? "scale(1.08)" : "scale(1)",
            transition: "transform 240ms cubic-bezier(0.34, 1.56, 0.64, 1)",
          }}
        >
          <Heart
            size={15}
            strokeWidth={2}
            fill={liked ? "#ef4444" : "none"}
            style={{
              color: liked ? "#ef4444" : isDark ? "#d4d4d8" : "#52525b",
              transition: "fill 180ms ease, color 180ms ease",
            }}
          />
        </button>
        <span>by</span>
        <a
          href={PORTFOLIO_URL}
          target="_blank"
          rel="noopener noreferrer"
          className="font-semibold underline-offset-4 transition-colors hover:underline"
          style={{ color: isDark ? "#f4f4f5" : "#18181b" }}
        >
          Prem Hari S
        </a>
      </p>
    </div>
  );
}
