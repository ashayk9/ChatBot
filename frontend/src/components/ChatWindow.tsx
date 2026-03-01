"use client";

import { useEffect, useRef } from "react";
import MessageBubble from "./MessageBubble";
import SuggestionChips from "./SuggestionChips";
import type { ChatMessage } from "@/lib/types";

interface Props {
  messages: ChatMessage[];
  isLoading: boolean;
  suggestions: string[];
  onSuggestionClick: (text: string) => void;
}

export default function ChatWindow({
  messages,
  isLoading,
  suggestions,
  onSuggestionClick,
}: Props) {
  const bottomRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, isLoading]);

  return (
    <div className="flex-1 overflow-y-auto px-4 py-6">
      {messages.map((msg, i) => (
        <MessageBubble key={i} message={msg} />
      ))}

      {/* Suggestion chips appear right after the last message */}
      {!isLoading && suggestions.length > 0 && (
        <SuggestionChips
          suggestions={suggestions}
          onSelect={onSuggestionClick}
        />
      )}

      {isLoading && (
        <div className="flex justify-start mb-4">
          <div className="w-8 h-8 rounded-full bg-[#0068b4] text-white flex items-center justify-center text-sm font-bold mr-2 mt-1 shrink-0">
            PS
          </div>
          <div className="bg-gray-100 rounded-2xl rounded-bl-md px-4 py-3">
            <div className="flex gap-1">
              <span className="w-2 h-2 bg-gray-400 rounded-full animate-bounce [animation-delay:0ms]" />
              <span className="w-2 h-2 bg-gray-400 rounded-full animate-bounce [animation-delay:150ms]" />
              <span className="w-2 h-2 bg-gray-400 rounded-full animate-bounce [animation-delay:300ms]" />
            </div>
          </div>
        </div>
      )}

      <div ref={bottomRef} />
    </div>
  );
}
