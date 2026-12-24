
# --- Who is GitHub? (AWS trusts ID cards signed by GitHub) ---
resource "aws_iam_openid_connect_provider" "github" {
url = "https://token.actions.githubusercontent.com"
client_id_list = ["sts.amazonaws.com"]
}



# --- The role GitHub may wear ---
resource "aws_iam_role" "github_actions" {
name = "github-actions-ecr-push"
assume_role_policy = jsonencode({
Version = "2012-10-17"
Statement = [{
Effect = "Allow"
Action = "sts:AssumeRoleWithWebIdentity"
Principal = { Federated = aws_iam_openid_connect_provider.github.arn }
Condition = {
StringEquals = { "token.actions.githubusercontent.com:aud" = "sts.amazonaws.com" }
StringLike = { "token.actions.githubusercontent.com:sub" = "repo:${var.github_repo}:*" }
}
}]
})
}



# --- What it may do: push to our image repository only ---
resource "aws_iam_role_policy" "ecr_push" {
name = "ecr-push"
role = aws_iam_role.github_actions.id
policy = jsonencode({
Version = "2012-10-17"
Statement = [
{ Effect = "Allow", Action = "ecr:GetAuthorizationToken", Resource = "*" },
{
Effect = "Allow"
Action = [
"ecr:BatchCheckLayerAvailability", "ecr:InitiateLayerUpload", "ecr:UploadLayerPart",
"ecr:CompleteLayerUpload", "ecr:PutImage", "ecr:BatchGetImage"
]
Resource = aws_ecr_repository.api.arn
}
]
})
}



output "github_actions_role_arn" {
value = aws_iam_role.github_actions.arn
}