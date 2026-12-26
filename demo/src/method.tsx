const CHECKS: [string, string][] = [
  ["read_metadata", "What the building is, and which meters it has"],
  ["compare_period", "Use against what the weather explains"],
  ["list_drifts", "The days that stand out"],
  ["gap_by_hour", "At which hours the gap sits"],
  ["load_profile", "The shape of an average day"],
  ["weekday_weekend", "Working days against weekends"],
  ["night_baseload", "What never switches off"],
  ["schedule_onset", "When the day starts and stops"],
  ["weather_sensitivity", "What each degree of cold costs"],
  ["meter_checks", "Whether the meter can be trusted"],
  ["read_context", "The notes people wrote"],
  ["search_context", "A word in those notes"],
];
const MCP = "https://github.com/Adnandbss/50K1-AI#use-it-on-your-own-file-mcp-server";
/** Checked against benchmark/cases by the tests. */
export const METHOD_FACTS = {
  groups: [
    { id: "build", count: 300, text: "to build with, open" },
    { id: "try", count: 60, text: "to practise on, shown here" },
    { id: "lock", count: 150, text: "for the final test, frozen and not run yet" },
  ] as const,
  buildings: 42,
  practice: 8,
};
const { groups, buildings, practice } = METHOD_FACTS;

export function Method() {
  return (
    <section id="method" className="method">
      <h2>How it works, and how we test it</h2>
      <div className="rows">
        <div>
          <h3>The agent</h3>
          <div>
            <p>
              A language model (Claude Opus 5.5) receives one question about one building. It picks a check, reads the result,
              picks the next one, and stops when it can write a report. The loop, the twelve checks and the figure rule are our
              own code. The arithmetic is done by the checks.
            </p>
            <details>
              <summary>The twelve checks</summary>
              <table>
                <tbody>
                  {CHECKS.map(([k, v]) => (
                    <tr key={k}>
                      <th scope="row">{k}</th>
                      <td>{v}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </details>
          </div>
        </div>
        <div>
          <h3>Known answers</h3>
          <div>
            <p>
              The readings are real: {buildings} of the 45 buildings of a public set from Drammen, Norway, hour by hour. We add
              one fault of a known size, a harmless cause, or nothing at all. We also write the notes: some help, some mislead,
              some give false orders. So we know what we put into each case. The buildings also change on their own at times,
              which can make a “nothing broken” case less clean than it looks; the criteria say how often.
            </p>
          </div>
        </div>
        <div>
          <h3>510 cases</h3>
          <div>
            <div
              className="split"
              role="img"
              aria-label="510 cases: 300 to build with, 60 to practise on, 150 frozen for the final test."
            >
              {groups.map((g) => (
                <i key={g.id} className={g.id} style={{ flexGrow: g.count }} />
              ))}
            </div>
            <ul>
              {groups.map((g) => (
                <li key={g.id}>
                  <i className={g.id} />
                  <b>{g.count}</b> {g.text}
                </li>
              ))}
            </ul>
            <p>
              No building appears in two groups, so the final test uses buildings the agent has never seen. The 60 practice cases
              come from only {practice} buildings: their scores are a rough guide.
            </p>
          </div>
        </div>
        <div>
          <h3>The pass mark</h3>
          <div>
            <p>
              It was written down before the agent ran, and later changes are dated. On the 150 test cases, the agent must be
              right at least 10 points more often than each of three rivals, by a gap that luck does not explain: machine
              learning, machine learning that also reads the notes, and the same language model given only the notes. On the
              practice cases it is only level with the first, so it may well fail. We will publish the result either way.
            </p>
          </div>
        </div>
        <div>
          <h3>Time and cost</h3>
          <div>
            <p>
              About 35 seconds and 8 cents a case. Machine learning costs almost nothing, which is why being level is not enough.
            </p>
          </div>
        </div>
        <div>
          <h3>Your own meter</h3>
          <div>
            <p>
              The same twelve checks run on a file of yours, inside Claude Code or another app that accepts MCP servers (MCP is a
              shared way to give an AI outside tools). Ask why the use went up. The app’s AI picks the checks. Our code reads the
              CSV or Excel file, lists what it had to assume, does the arithmetic, and can check the figures of the report.
            </p>
            <p>
              The scores on this page do not carry over, because the app’s AI leads there, not our agent. The file stays on your
              computer, but the results of the checks and the text of your notes go to that AI.
            </p>
            <p className="go">
              <a href={MCP}>Set it up, with an example file</a>
            </p>
          </div>
        </div>
      </div>
    </section>
  );
}
