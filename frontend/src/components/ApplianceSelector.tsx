"use client";

interface Props {
  selected: "refrigerator" | "dishwasher" | null;
  onSelect: (appliance: "refrigerator" | "dishwasher" | null) => void;
}

export default function ApplianceSelector({ selected, onSelect }: Props) {
  const options = [
    { value: "refrigerator" as const, label: "🧊 Refrigerator", emoji: "🧊" },
    { value: "dishwasher" as const, label: "🍽️ Dishwasher", emoji: "🍽️" },
  ];

  return (
    <div className="flex gap-2 px-4 py-2 border-b border-gray-200 bg-gray-50">
      <span className="text-xs text-gray-500 self-center mr-1">Appliance:</span>
      {options.map((opt) => (
        <button
          key={opt.value}
          onClick={() => onSelect(selected === opt.value ? null : opt.value)}
          className={`text-xs px-3 py-1.5 rounded-full border transition-colors ${
            selected === opt.value
              ? "bg-[#0068b4] text-white border-[#0068b4]"
              : "bg-white text-gray-700 border-gray-300 hover:border-[#0068b4]"
          }`}
        >
          {opt.label}
        </button>
      ))}
      {selected && (
        <span className="text-xs text-gray-400 self-center ml-1">
          (click again to clear)
        </span>
      )}
    </div>
  );
}
