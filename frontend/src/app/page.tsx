"use client";

import ChatWindow from "@/components/ChatWindow";
import ChatInput from "@/components/ChatInput";
import ApplianceSelector from "@/components/ApplianceSelector";
import { useChat } from "@/lib/useChat";

export default function Home() {
  const {
    messages,
    isLoading,
    error,
    appliance,
    sendMessage,
    clearChat,
    setAppliance,
    quickStarts,
  } = useChat();

  const isInitialGreeting =
    messages.length === 1 && messages[0]?.role === "assistant";

  const suggestions = isInitialGreeting ? quickStarts : [];

  return (
    <div className="flex flex-col h-screen max-w-3xl mx-auto">
      <header className="bg-[#0068b4] text-white px-6 py-4 flex items-center justify-between shrink-0">
        <div className="flex items-center gap-3">
          <div className="w-10 h-10 rounded-full bg-white/20 flex items-center justify-center text-lg font-bold">
            PS
          </div>
          <div>
            <h1 className="text-lg font-semibold leading-tight">
              PartSelect Assistant
            </h1>
            <p className="text-xs text-white/70">
              Refrigerator &amp; Dishwasher Parts
            </p>
          </div>
        </div>
        <button
          onClick={clearChat}
          className="text-xs text-white/70 hover:text-white border border-white/30
                     rounded-full px-3 py-1 transition-colors"
        >
          New Chat
        </button>
      </header>

      {/* Appliance selector */}
      <ApplianceSelector selected={appliance} onSelect={setAppliance} />

      <ChatWindow
        messages={messages}
        isLoading={isLoading}
        suggestions={suggestions}
        onSuggestionClick={sendMessage}
      />

      {error && (
        <div className="bg-red-50 border-t border-red-200 px-4 py-2 text-sm text-red-700">
          {error}
        </div>
      )}

      <ChatInput onSend={sendMessage} disabled={isLoading} />
    </div>
  );
}
