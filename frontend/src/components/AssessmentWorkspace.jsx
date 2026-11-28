import DecisionBanner from './DecisionBanner.jsx';
import ConfidencePanel from './ConfidencePanel.jsx';
import TelemetryGrid from './TelemetryGrid.jsx';
import NoteIntelligence from './NoteIntelligence.jsx';
import ReasoningTrace from './ReasoningTrace.jsx';

export default function AssessmentWorkspace({ assessment, pass, confirmation, threshold }) {
  return (
    <div className="workspace">
      <DecisionBanner assessment={assessment} pass={pass} confirmation={confirmation} />
      <div className="ws-row">
        <ConfidencePanel assessment={assessment} threshold={threshold} />
        <NoteIntelligence analysis={assessment.note_analysis} layer3={assessment.reasoning_trace.layer3} />
      </div>
      <TelemetryGrid parameters={assessment.parameters} phase={assessment.orbit_phase} />
      <ReasoningTrace trace={assessment.reasoning_trace} />
    </div>
  );
}
