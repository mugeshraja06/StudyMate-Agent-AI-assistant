"""Navigation permissions for long-running application operations."""

PAGE_LABELS = ('Chat', 'Add study material', 'My materials')


def disabled_navigation_pages(operation):
    """Return pages that should be disabled for the active operation.

    Indexing intentionally leaves My Materials available for read-only viewing;
    mutation controls on that page remain disabled while any operation is active.
    """
    if operation == 'chat':
        return {'Add study material', 'My materials'}
    if operation == 'indexing':
        return {'Chat'}
    if operation in {'deleting', 'clearing', 'clearing_chat'}:
        return {'Chat', 'Add study material'}
    if operation is None:
        return set()
    # Fail closed for an unknown/transient operation state.
    return set(PAGE_LABELS)
