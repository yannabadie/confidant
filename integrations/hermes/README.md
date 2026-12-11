# Confidant in Hermes Agent

Two pieces, both running on the user's Mac:

1. **The MCP server**, for conversations: an entry under `mcp_servers` in the Hermes profile's
   `config.yaml` whose command runs, from the repository folder,
   `/bin/sh scripts/with-keys.sh .venv/bin/python -m confidant --home ~/.confidant serve-mcp`
   (`with-keys.sh` reads the API keys from the macOS keychain, so none is written in the config).
   `hermes mcp test confidant` then lists the six tools. The skill in [`confidant/SKILL.md`](confidant/SKILL.md)
   (copied to the profile's `skills/` folder) tells the agent how to use them: answers through
   `guarded_answer`, facts through `memory_record`, the brief through `daily_brief`.

2. **The morning brief**, without any model on the Hermes side: a cron job in no-agent mode runs
   [`confidant-brief.sh`](confidant-brief.sh) every day at 07:30 and delivers its standard output to
   Telegram (on failure, the error is delivered locally instead). The script prints
   `python -m confidant brief --delivery`: the brief built from the draft, where each private item is only
   its label, for example `[private: health appointment]`.

3. **A Hermes agent on Nemotron.** [`profile-config.yaml`](profile-config.yaml) is the profile we use for a
   Hermes agent that runs on Nemotron through Nebius Token Factory and reaches the memory only through
   the MCP server above (`hermes -p confidant chat -t mcp-confidant -s confidant`). Hermes reads the key from
   the keychain with its `secrets.command` helper: a key exported in the shell does not reach a Hermes gateway
   that is already running. The first session, on 28 October 2026 with Nemotron 3 Super
   (`nvidia/nemotron-3-super-120b-a12b`), is in [`docs/hermes-agent-session.md`](../../docs/hermes-agent-session.md).
   Token Factory retires that model from Serverless on 21 December 2026
   ([deprecations](https://docs.tokenfactory.nebius.com/model-deprecations-december-2026)), so the file now
   names the replacement Nebius recommends, Nemotron 3.5 Super VL (`nvidia/Nemotron-3.5-Super-VL`). The agent
   has not run on it yet, and a profile copied from an earlier version of this file still names the retired
   model: change its `model.default` too.

On our Mac the job was created on 26 October 2026 (job id `f4cb9c44c57b`). Each delivery is listed in
[`docs/hermes-deliveries.md`](../../docs/hermes-deliveries.md) as soon as it has happened, with the text
Telegram received.
