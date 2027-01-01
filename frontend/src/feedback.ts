const NEW_ISSUE = 'https://github.com/Tech-Flicks/ModelVault/issues/new'

// The file names and the "version" field id are those in .github/ISSUE_TEMPLATE.
export const FEEDBACK = `${NEW_ISSUE}/choose`
export const IDEA = `${NEW_ISSUE}?template=idea.yml`
export const problem = (version = '') => `${NEW_ISSUE}?template=problem.yml&version=${encodeURIComponent(version)}`
