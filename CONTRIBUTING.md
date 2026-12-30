# Contributing

Please use the issue forms for bugs and feature requests, and open a pull
request with a short explanation of the change and how you checked it. Provide
minimal, synthetic reproduction data. Before posting, review your branch name,
commits, diff, logs, screenshots, and PR text for private information. Keep
internal tracker references in the internal tracker.

For a security issue, contact maintainers privately instead of opening a
public issue.

## Package releases

Push a version tag at the current tip of `main` (`core-v*` for metergraph-core).
The workflow checks the commit before building and publishes automatically
after validation. A merge alone does not publish a package.
