"""QR labels that open the companion's item page (#8).

- ``urls``: the URL encoded in a label (``<base url>/item/<asset id>``) and links back to Homebox.
- ``stock``: label stock geometry (Avery sheets, single labels for label printers).
- ``pdf``: the label sheet PDF (``reportlab`` + ``qrcode``).
- ``context``: template context for the item-page partials (``partials/next_maintenance.html``,
  ``partials/item_actions.html``).

The QR target decision is ``docs/adr/0003-qr-target.md``.
"""
