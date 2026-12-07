import { Activity } from "lucide-react";

export function Brand() {
  return (
    <div className="brand">
      <div className="brand-mark" aria-hidden="true">
        <Activity size={18} strokeWidth={2.2} />
      </div>
      <div>
        <div className="brand-name">LogPulse</div>
        <div className="brand-subtitle">Predictive incident intelligence</div>
      </div>
    </div>
  );
}
