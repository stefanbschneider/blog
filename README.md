# blog

My new blog, based on Quarto.

* GitHub repo (public!): https://github.com/stefanbschneider/blog
* Published blog: https://stefanbschneider.github.io/blog/
* My old blog, based on fastpages (now offline/migrated): https://github.com/stefanbschneider/old-blog

Setup:

* Install a Quarto version that matches your CPU: https://quarto.org/docs/download/. On Apple Silicon Macs, use Quarto >= 1.4 (native arm64 Pandoc). Old versions ship an Intel-only Pandoc, which fails with `Bad CPU type in executable`.
* Without admin rights, extract the macOS `.tar.gz` to `~/opt/quarto` and symlink `~/opt/quarto/bin/quarto` into a directory early on your `PATH`, e.g., `/opt/homebrew/bin`.

Writing/editing blog posts:

* Add/adjust new posts in the `posts/` directory. Plain markdown or `.qmd` for executable code cells.
* Use `quarto preview` to locally preview the page. There's also a VSCode extension that allows preview within VSCode (enable preview on save).
* Commit the changes to `main`. This is where the page's source lives. This does not publish the changes yet!
* To publish the changes, run `quarto publish` and confirm publishing to GitHub pages. This generates the html and pushes it to a `gh-pages` branch, from where the blog is served. No GitHub actions needed.

Further info and tips: https://quarto.org/docs/guide/
