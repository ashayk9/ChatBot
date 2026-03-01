"use client";

interface Props {
  suggestions: string[];
  onSelect: (text: string) => void;
}

export default function SuggestionChips({ suggestions, onSelect }: Props) {
  if (!suggestions.length) return null;

  return (
    <div className="flex flex-wrap gap-2 mb-4 ml-10">
      {suggestions.map((s, i) => (
        <button
          key={i}
          onClick={() => onSelect(s)}
          className="text-xs border border-[#0068b4]/30 text-[#0068b4] rounded-full
                     px-3 py-1.5 hover:bg-[#0068b4]/10 transition-colors"
        >
          {s}
        </button>
      ))}
    </div>
  );
}
