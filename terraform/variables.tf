variable "region" {
  type    = string
  default = "ap-south-1"
}

variable "project" {
  type    = string
  default = "ppe-detection"
}

variable "instance_type" {
  type    = string
  default = "g4dn.xlarge"
  # set to "t3.large" for cpu-only smoke testing.
}

variable "key_name" {
  type        = string
  description = "existing ec2 keypair name"
}

variable "vpc_id" {
  type        = string
  description = "vpc to drop the instance into"
}

variable "subnet_id" {
  type        = string
  description = "subnet (public) for the instance"
}

variable "ssh_cidrs" {
  type    = list(string)
  default = ["0.0.0.0/0"]
}
