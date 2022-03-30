# terraform notes

A pinned ALB + listener + target group module is on the todo list. For now the
ALB is hand-rolled in the console, hooked to the EC2 via the target group on
port 80.

To extend this module:
- add `aws_lb` (type=application, two public subnets, sg with :443 + :80 in)
- add `aws_lb_target_group` (port=80, healthcheck=/api/health)
- add `aws_lb_target_group_attachment` for the EC2 instance
- add `aws_lb_listener` on :443 with the ACM cert (use `aws_acm_certificate`)
- add a redirect listener on :80 -> :443

Until then, see `docs/deploy.md` for the manual steps.

## State

State lives in S3 (encrypted) + DynamoDB lock table. Backend config is in
`backend.tf` (kept out of git via .gitignore).

```hcl
terraform {
  backend "s3" {
    bucket         = "<your-tf-state-bucket>"
    key            = "ppe-detection/terraform.tfstate"
    region         = "ap-south-1"
    encrypt        = true
    dynamodb_table = "tf-locks"
  }
}
```
