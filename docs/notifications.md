# Notifications for due maintenance

The companion does not send reminders itself. It writes accepted maintenance tasks to Homebox
as scheduled entries ([maintenance.md](maintenance.md)), and **Homebox's notifiers** send the
reminder when an entry is due.

> Homebox behaviour below is for Homebox v0.27.1, as checked by the Homebox API spike (#3,
> comment on issue #1; full write-up in `docs/homebox-api.md`).

## How Homebox notifies

- Notifiers are [Shoutrrr](https://containrrr.dev/shoutrrr/) URLs stored in Homebox
  (API: `/v1/notifiers`, plus `/v1/notifiers/test`). Every enabled notifier gets the message.
- Homebox sends **one message a day at 08:00 container-local time**, listing the maintenance
  entries whose scheduled date is **exactly today** and that are not completed.
- There are **no advance reminders, no overdue reminders and no links** in the message. An entry
  you do not complete on its day is not mentioned again; check the item's maintenance list in
  Homebox, or subscribe to the companion's calendar feed (#7) for an overview.
- The container-local time is the Homebox container's time zone. Set `TZ` (e.g.
  `TZ=America/Chicago`) on the `homebox` service in `~/docker/homebox/docker-compose.yml`,
  otherwise it is UTC and the message arrives at 08:00 UTC.
- The message names the entry (the task name the companion wrote). The interval, parts and the
  manual page are in the entry's description in Homebox.
- To get warned earlier than the due date, set the task's "last done" a little earlier, or
  shorten the interval when accepting it.

## Set up a notifier

1. Log in to Homebox as the user that should get the reminders (the companion's own user is
   only for the API; notifiers on it are fine too if everyone in the household shares one
   group).
2. Open **Profile** (user menu) -> **Notifiers** -> **Create**.
3. Give it a name, paste a Shoutrrr URL (below), keep **Enabled** on, and save.
4. Use **Test** to send a test message.
5. Check the whole chain: on an item's maintenance review page, accept a task with a "last done"
   date exactly one interval ago (so it is due today), before 08:00 container time, and wait for
   the daily run.

## Shoutrrr URLs

Replace the placeholders; URL-encode special characters in passwords and tokens.

### ntfy

Phone push notifications through [ntfy](https://ntfy.sh) (public server or self-hosted).

```
ntfy://ntfy.sh/<your-secret-topic>
ntfy://<user>:<password>@ntfy.example.org/<topic>
ntfy://ntfy.lan:8080/<topic>?scheme=http          # self-hosted over plain HTTP on the LAN
```

Pick a hard-to-guess topic name on the public server; anyone who knows it can read it. Subscribe
to the topic in the ntfy app.

### Email (SMTP)

```
smtp://<user>:<password>@<smtp-host>:587/?from=<from-address>&to=<to-address>&usestarttls=yes
```

For Gmail use an app password and `smtp.gmail.com:587`. Several recipients:
`to=<a>,<b>`. Port 465 (implicit TLS): `...:465/?...&encryption=ImplicitTLS`.

### Discord

Create a webhook (channel settings -> Integrations -> Webhooks). From the webhook URL
`https://discord.com/api/webhooks/<id>/<token>` build:

```
discord://<token>@<id>
```

### Others

Shoutrrr also supports Telegram (`telegram://<bot-token>@telegram?chats=<chat-id>`), Pushover,
Gotify, Matrix, Slack, Teams and a generic webhook (`generic://...`). See the
[Shoutrrr services list](https://containrrr.dev/shoutrrr/services/overview/).

## Troubleshooting

- **No message**: the entry must have a scheduled date of exactly today and no completed date,
  and the notifier must be enabled. Entries created after 08:00 for today are only reported if
  the run has not happened yet. Check the Homebox logs (`docker compose logs homebox`) around
  08:00 for notifier errors.
- **Wrong day**: check `TZ` on the Homebox container.
- **No next entry after completing**: complete the entry in Homebox (do not delete it); the
  companion schedules the next one on the next sync, or when you press "Check for completed
  tasks" (see Recurrence in [maintenance.md](maintenance.md)).
- **Secrets**: notifier URLs contain passwords/tokens and live in Homebox's database, which the
  `~/docker/homebox/backup.sh` backup includes. Treat backups accordingly.
