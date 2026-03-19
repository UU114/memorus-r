//! `memorus-r learn` subcommand — add new knowledge to the memory system.

use crate::output;

/// Run the learn command to ingest a new piece of knowledge.
pub async fn run(
    content: &str,
    tags: Option<&str>,
    user_id: Option<&str>,
) -> anyhow::Result<()> {
    println!("{}", output::format_header("Learn New Knowledge"));
    output::print_separator();

    println!("  Content:   {content}");

    if let Some(tags) = tags {
        let formatted: Vec<String> = tags.split(',').map(|t| output::format_tag(t.trim())).collect();
        println!("  Tags:      {}", formatted.join(" "));
    }

    if let Some(uid) = user_id {
        println!("  User ID:   {uid}");
    }

    output::print_separator();

    // TODO: Create a BulletMetadata from the content, run it through the ACE
    // pipeline (reflect -> curate -> store), and report the result.

    output::print_warning("Learn requires an active storage connection. Knowledge was not persisted.");

    Ok(())
}
