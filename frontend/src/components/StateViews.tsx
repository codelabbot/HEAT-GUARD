import { AlertCircle, Inbox, Loader2, WifiOff } from "lucide-react";

export function LoadingState({ text = "Loading real data from backend..." }: { text?: string }) {
  return (
    <div
      role="status"
      className="flex items-center justify-center gap-3 rounded-2xl border border-slate-300 bg-white p-8 text-slate-700 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-300"
    >
      <Loader2 className="h-5 w-5 animate-spin" aria-hidden="true" />
      <span className="text-sm font-medium">{text}</span>
    </div>
  );
}

export function ErrorState({ message, onRetry }: { message: string; onRetry?: () => void }) {
  return (
    <div
      role="alert"
      className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border-2 border-red-600 bg-red-50 p-5 text-red-950 dark:border-red-500 dark:bg-red-950/50 dark:text-red-100"
    >
      <div className="flex items-start gap-3">
        <AlertCircle className="mt-0.5 h-5 w-5 shrink-0" aria-hidden="true" />
        <div>
          <div className="font-bold">Request failed</div>
          <div className="text-sm">{message}</div>
        </div>
      </div>
      {onRetry && (
        <button
          onClick={onRetry}
          className="rounded-lg border border-red-700 bg-white px-3 py-1.5 text-sm font-semibold text-red-900 hover:bg-red-100 dark:border-red-400 dark:bg-red-950 dark:text-red-100"
        >
          Retry
        </button>
      )}
    </div>
  );
}

export function EmptyState({ title, description }: { title: string; description: string }) {
  return (
    <div className="flex flex-col items-center justify-center rounded-2xl border border-dashed border-slate-400 bg-white p-8 text-center dark:border-slate-700 dark:bg-slate-900">
      <Inbox className="mb-2 h-7 w-7 text-slate-500" aria-hidden="true" />
      <div className="font-bold text-slate-900 dark:text-slate-100">{title}</div>
      <div className="mt-1 max-w-md text-sm text-slate-600 dark:text-slate-400">{description}</div>
    </div>
  );
}

export function DisconnectedState({ message }: { message: string }) {
  return (
    <div
      role="alert"
      className="flex items-start gap-3 rounded-2xl border-2 border-slate-600 bg-slate-200 p-5 text-slate-900 dark:border-slate-500 dark:bg-slate-800 dark:text-slate-100"
    >
      <WifiOff className="mt-0.5 h-5 w-5 shrink-0" aria-hidden="true" />
      <div>
        <div className="font-bold">Backend disconnected — safety status unknown</div>
        <div className="text-sm">{message}</div>
      </div>
    </div>
  );
}
