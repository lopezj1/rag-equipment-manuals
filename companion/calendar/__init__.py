"""ICS calendar feed and defer (#7).

- ``offsets``: parse ``1d|1w|1m|<n>d`` and apply it to a date (month ends clamp).
- ``defer``: ``defer_entry(homebox, item_id, entry_id, offset)`` moves a Homebox maintenance
  entry and logs the deferral in its description.
- ``links``: HMAC-signed, single-purpose defer tokens for calendar event descriptions.
- ``feed``: builds the ``VCALENDAR`` of all scheduled maintenance.
"""
